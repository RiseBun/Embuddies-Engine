//! Stream reproducible native trajectories, one JSON object per control boundary.
use emb_cuda::physics::ContactBatch;
use emb_world::{family, native::coordinates, scene};
use serde_json::json;
use std::{
    ffi::OsString,
    fs,
    io::{self, Write},
};
type R<T> = Result<T, Box<dyn std::error::Error>>;
const HELP: &str =
    "emb batch FAMILY.json ACTIONS.json [--worlds N] [--stride N] [--seed N] [--workers N] [--cuda-physics N]";
enum Commands {
    Shared(Vec<Vec<f64>>),
    Separate(Vec<Vec<Vec<f64>>>),
}
pub fn run(mut args: impl Iterator<Item = OsString>) -> R<()> {
    let raw = emb_world::mjcf::read_scene(args.next().ok_or(HELP)?)?;
    let data = fs::read(args.next().ok_or(HELP)?)?;
    let controls = match serde_json::from_slice(&data) {
        Ok(xs) => Commands::Shared(xs),
        Err(_) => Commands::Separate(serde_json::from_slice(&data)?),
    };
    let (mut n, mut stride, mut seed, mut device) = (1usize, 1usize, 7u64, None);
    let mut requested = None;
    while let Some(k) = args.next() {
        let v = args.next().ok_or(HELP)?;
        let v = v.to_str().ok_or(HELP)?;
        match k.to_str().ok_or(HELP)? {
            "--worlds" => n = v.parse()?,
            "--workers" if requested.is_none() => requested = Some(v.parse::<usize>()?),
            "--stride" => stride = v.parse()?,
            "--seed" => seed = v.parse()?,
            "--cuda-physics" if device.is_none() => device = Some(v.parse::<i32>()?),
            _ => return Err(HELP.into()),
        }
    }
    if !(1..=4096).contains(&n) || !(1..=512).contains(&stride) {
        return Err(HELP.into());
    }
    if requested.is_some_and(|k| !(1..=64).contains(&k) || device.is_some()) {
        return Err(HELP.into());
    }
    let workers = requested
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(64)
        })
        .min(n);
    let mut scenes = Vec::with_capacity(n);
    let mut attempts = Vec::with_capacity(n);
    for lane in 0..n {
        let mut selected = None;
        for attempt in 0..16 {
            let sample = family::sample(&raw, seed, lane as u64, attempt)?;
            let t = scene::compile(sample.as_bytes())?;
            let depth = t.world.initial_penetration();
            if depth.is_finite() && depth <= 1e-5 {
                selected = Some(t);
                attempts.push(attempt);
                break;
            }
        }
        scenes.push(selected.ok_or("initial overlap after 16 samples")?);
    }
    let steps = match &controls {
        Commands::Shared(xs) => xs.len(),
        Commands::Separate(xs) => xs.len(),
    };
    if steps == 0 {
        return Err("empty action sequence".into());
    }
    for i in 0..steps {
        let valid = match &controls {
            Commands::Shared(xs) => scenes.iter().all(|s| s.world.valid_target(&xs[i])),
            Commands::Separate(xs) => {
                xs[i].len() == n
                    && scenes
                        .iter()
                        .zip(&xs[i])
                        .all(|(s, u)| s.world.valid_target(u))
            }
        };
        if !valid {
            return Err(format!("invalid lane count or actuator target at frame {i}").into());
        }
    }
    let mut gpu = device
        .map(|id| ContactBatch::new(id, &scenes.iter().map(|s| &s.world).collect::<Vec<_>>(), n))
        .transpose()?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    let t = &scenes[0];
    writeln!(
        out,
        "{}",
        json!({"schema":"emb.batch.v1","cpu_workers":if gpu.is_some(){0}else{n.div_ceil(n.div_ceil(workers))},"backend":if gpu.is_some(){"cuda"}else{"cpu"},"device":device,"seed":seed,"stride":stride,"attempts":attempts,"joints":t.joints,"free_bodies":t.free.iter().map(|x|&x.0).collect::<Vec<_>>(),"parts":t.labels,"dt":t.dt})
    )?;
    if gpu.is_none() && workers > 1 {
        return stream_cpu(&mut scenes, &controls, steps, stride, workers, &mut out);
    }
    for i in 0..=steps {
        let states = observe(&scenes);
        writeln!(
            out,
            "{}",
            json!({"tick":scenes[0].world.state.tick,"states":states})
        )?;
        out.flush()?;
        if i == steps {
            break;
        }
        let shared;
        let u = match &controls {
            Commands::Shared(xs) => {
                shared = vec![xs[i].clone(); n];
                &shared
            }
            Commands::Separate(xs) => &xs[i],
        };
        if let Some(g) = &mut gpu {
            let full = g.step_full(u, stride)?;
            for (s, row) in scenes.iter_mut().zip(full.chunks_exact(g.full_width())) {
                s.world.sync_device(row, stride as u64)?;
            }
        } else {
            for (s, a) in scenes.iter_mut().zip(u) {
                s.world.advance(a, stride)?;
            }
        }
    }
    Ok(())
}

fn observe(scenes: &[scene::Scene]) -> Vec<serde_json::Value> {
    let mut states = Vec::with_capacity(scenes.len());
    for t in scenes {
        let w = &t.world;
        let (q, v) = coordinates(w);
        states.push(json!({"sensors":t.sensors.sample(w,t.dt),"qpos":q,"qvel":v,"equality_residuals":w.equality_residuals(),"ncon":w.contacts.len(),"contacts":w.contacts.iter().map(|c|json!({"a":c.a,"b":c.b,"impulse":c.impulse})).collect::<Vec<_>>() }));
    }

    states
}

// Each worker owns a fixed range of worlds for the entire run. Bound the
// number of frames in flight and merge in lane order, even on early EOF.
fn stream_cpu(
    scenes: &mut [scene::Scene],
    controls: &Commands,
    steps: usize,
    stride: usize,
    workers: usize,
    out: &mut impl Write,
) -> R<()> {
    std::thread::scope(|scope| -> R<()> {
        let mut receivers = vec![];
        let chunk = scenes.len().div_ceil(workers);
        for (k, lanes) in scenes.chunks_mut(chunk).enumerate() {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<_, &'static str>>(1);
            receivers.push(rx);
            std::thread::Builder::new().spawn_scoped(scope, move || {
                for i in 0..=steps {
                    if i > 0 {
                        for (j, t) in lanes.iter_mut().enumerate() {
                            let a = match controls {
                                Commands::Shared(xs) => &xs[i - 1],
                                Commands::Separate(xs) => &xs[i - 1][k * chunk + j],
                            };
                            if let Err(e) = t.world.advance(a, stride) {
                                let _ = tx.send(Err(e));
                                return;
                            }
                        }
                    }
                    if tx
                        .send(Ok((lanes[0].world.state.tick, observe(lanes))))
                        .is_err()
                    {
                        return;
                    }
                }
            })?;
        }
        for i in 0..=steps {
            let tick = (i * stride) as u64;
            let mut states = Vec::new();
            for rx in &receivers {
                let (actual, part) = rx.recv()??;
                if tick != actual {
                    return Err("inconsistent worker tick".into());
                }
                states.extend(part);
            }
            writeln!(out, "{}", json!({"tick":tick,"states":states}))?;
            out.flush()?;
        }
        Ok(())
    })
}
