//! Independent native episodes with a per-episode publication boundary.
#[path = "imitate.rs"]
pub mod imitate;
use crate::{ppo::contract, simulate::Sensors};
use emb_agent::ppo::Policy;
use emb_runtime::{
    native::NativeRuntime,
    task::PositionTask,
    training::{Layout, TrackingControl, STRIDE},
};
use emb_world::{family, native::coordinates, scene};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};
type R<T> = Result<T, Box<dyn std::error::Error>>;
const HELP:&str="emb episodes FAMILY.json DIR --episodes N [--seed N] [--workers N] [--shooting | --policy RUN | --imitation MODEL | --actions FILE --stride N [--servo FILE]] [--frames [--visual] [--studio] [--cuda N]] [--resume]";
enum Mode {
    Imitation(imitate::Model),
    Goal,
    Shooting,
    Replay(Vec<Vec<f64>>, usize),
    Policy(Policy, Value),
}
struct Pad {
    joint: usize,
    part: usize,
    direction: f64,
    threshold: f64,
    servo: emb_runtime::feedback::ForceServo,
}
fn bind(config: &Value, scene: &scene::Scene) -> R<Vec<Pad>> {
    let mut pads = vec![];
    if config.is_null() {
        return Ok(pads);
    }
    let specs = config
        .as_array()
        .filter(|x| !x.is_empty())
        .ok_or("expected servo array")?;
    for x in specs {
        let text = |k: &str| x[k].as_str().ok_or("servo binding missing");
        let val = |k: &str| x[k].as_f64().ok_or("servo coefficient missing");
        let name = text("joint")?;
        let joint = scene
            .joints
            .iter()
            .position(|n| n == name)
            .ok_or("servo joint unknown")?;
        let body = text("body")?;
        let shape = text("part")?;
        let part = scene
            .labels
            .iter()
            .position(|(b, p)| b == body && p == shape)
            .ok_or("servo pad unknown")?;
        let direction = val("direction")?;
        if direction.abs() != 1. || pads.iter().any(|p: &Pad| p.joint == joint) {
            return Err("duplicate joint or invalid direction".into());
        }
        let servo = emb_runtime::feedback::ForceServo::new(
            serde_json::from_value(x["reaction"].clone())?,
            [
                val("gain")?,
                val("preload")?,
                val("ratio")?,
                val("ceiling")?,
                val("travel")?,
                val("rate")?,
            ],
        )?;
        pads.push(Pad {
            joint,
            part,
            direction,
            threshold: val("threshold")?,
            servo,
        });
    }
    Ok(pads)
}
struct Run {
    gpu: Option<std::sync::Arc<emb_cuda::CudaCamera>>,
    servo: Value,
    raw: String,
    mode: Mode,
    seed: u64,
    frames: bool,
    visual: bool,
    studio: bool,
    root: PathBuf,
    key: String,
}
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn file_hash(p: &Path) -> R<String> {
    if !p.symlink_metadata()?.is_file() {
        return Err("expected regular file".into());
    }
    let mut h = Sha256::new();
    io::copy(&mut fs::File::open(p)?, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}
fn save(p: &Path, b: &[u8]) -> R<()> {
    let mut f = fs::File::create_new(p)?;
    f.write_all(b)?;
    f.sync_all()?;
    Ok(())
}
fn number(t: &Value, k: &str, default: u64) -> R<u64> {
    Ok(match t.get(k) {
        None => default,
        Some(n) => n.as_u64().ok_or_else(|| format!("invalid {k}"))?,
    })
}
impl Run {
    fn stage(&self, index: usize) -> PathBuf {
        self.root.join(format!(
            ".pending-{}-{}-{}",
            index,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ))
    }
    fn files(&self, folder: &Path) -> R<Value> {
        let mut files = json!({});
        for name in ["scene.json", "states.jsonl"].into_iter().chain(
            [
                "camera.json",
                "rgb.u8",
                "depth.f32",
                "part.u16",
                "normal.f32",
            ]
            .into_iter()
            .filter(|_| self.frames),
        ) {
            files[name] = json!(file_hash(&folder.join(name))?);
        }
        Ok(files)
    }
    fn episode(&self, index: usize) -> R<bool> {
        let target = self.root.join(format!("episode-{index:06}"));
        if target.try_exists()? {
            if !target.symlink_metadata()?.is_dir() {
                return Err("invalid episode directory".into());
            }
            let raw = fs::read(target.join("episode.json"))?;
            let row: Value = serde_json::from_slice(&raw)?;
            if row["run"] != self.key
                || row["index"] != index
                || row["files"] != self.files(&target)?
            {
                return Err("published episode mismatch, refusing overwrite".into());
            }
            return Ok(false);
        }
        let mut selected = None;
        for attempt in 0..16 {
            let raw = family::sample(&self.raw, self.seed, index as u64, attempt)?;
            let scene = scene::compile(raw.as_bytes())?;
            let depth = scene.world.initial_penetration();
            if depth.is_finite() && depth <= 1e-5 {
                selected = Some((raw, scene, attempt));
                break;
            }
        }
        let (raw, t, attempt) = selected.ok_or("initial overlap after 16 samples")?;
        let doc: Value = serde_json::from_str(&raw)?;
        let spec = &doc["task"];
        let (stride, horizon) = match &self.mode {
            Mode::Imitation(model) => (model.stride, model.phases.len() as u64),
            Mode::Replay(actions, n) => (*n, actions.len() as u64),
            _ => (
                usize::try_from(number(spec, "decimation", 10)?)?,
                number(spec, "horizon", 0)?,
            ),
        };
        if !(1..=100000).contains(&stride) || !(1..=1_000_000).contains(&horizon) {
            return Err("invalid decimation or horizon".into());
        }
        let goal: Vec<f64> = if matches!(self.mode, Mode::Replay(..) | Mode::Imitation(_)) {
            vec![]
        } else {
            serde_json::from_value(spec["goal"].clone())?
        };
        let control = if let Mode::Policy(policy, expected) = &self.mode {
            let layout = Layout::read(&t)?;
            if stride != STRIDE || contract(&layout) != *expected {
                return Err("policy contract mismatch".into());
            }
            Some(TrackingControl::new(&layout, &goal, policy)?)
        } else {
            None
        };
        if let Mode::Replay(rows, _) = &self.mode {
            if rows.iter().any(|a| !t.world.valid_target(a)) {
                return Err("invalid replay command".into());
            }
        }
        let sensors_bc = if let Mode::Imitation(model) = &self.mode {
            model.bind(&t, &doc)?
        } else {
            vec![]
        };
        let mut pads = bind(&self.servo, &t)?;
        let mut previous = vec![[0.; 3]; t.labels.len()];
        let tmp = self.stage(index);
        let mut sensors = if self.frames {
            let mut s = Sensors::new(
                tmp.clone(),
                raw.as_bytes(),
                &t,
                self.visual,
                self.studio,
                self.gpu.clone(),
            )?;
            s.workers = 1;
            Some(s)
        } else {
            fs::create_dir(&tmp)?;
            None
        };
        let mut log = if !self.frames {
            Some(io::BufWriter::new(fs::File::create_new(
                tmp.join("states.jsonl"),
            )?))
        } else {
            None
        };
        save(&tmp.join("scene.json"), raw.as_bytes())?;
        let mut runtime = NativeRuntime::new(t.world);
        let mut task = if matches!(self.mode, Mode::Replay(..) | Mode::Imitation(_)) {
            None
        } else {
            Some(
                PositionTask::new(
                    &runtime,
                    goal.clone(),
                    spec["tolerance"].as_f64().ok_or("missing tolerance")?,
                    horizon,
                    stride,
                    0.,
                )?
                .settling(
                    number(spec, "hold_steps", 1)?,
                    serde_json::from_value(spec["velocity_tolerance"].clone())?,
                )?,
            )
        };
        let (q, v) = coordinates(runtime.world());
        let mut row = json!({"schema":"emb.trajectory.v1","tick":0,"time":0.,"dt":t.dt,"stride":stride,
      "joints":t.joints,"free_bodies":t.free.iter().map(|x|&x.0).collect::<Vec<_>>(),
      "parts":t.labels,"qpos":q,"qvel":v,"initial_penetration":runtime.world().initial_penetration()});
        let mut count = 0;
        let mut outcome = "replayed";
        let mut total = 0.;
        loop {
            if let Some(s) = sensors.as_mut() {
                s.write(runtime.world(), &row)?
            }
            if let Some(f) = log.as_mut() {
                writeln!(f, "{row}")?
            }
            if count >= horizon || outcome != "replayed" {
                break;
            }
            let mut proposal = None;
            let mut action = match &self.mode {
                Mode::Imitation(model) => model.act(count as usize, &row, &sensors_bc)?,
                Mode::Replay(actions, _) => actions[count as usize].clone(),
                Mode::Goal => goal.clone(),
                Mode::Policy(..) => control
                    .as_ref()
                    .ok_or("missing policy")?
                    .action(runtime.world())?,
                Mode::Shooting => {
                    let (action, i, candidates) = task
                        .as_ref()
                        .ok_or("missing task")?
                        .propose(&runtime, 8, 1)?;
                    proposal = Some(
                        json!({"index":i,"returns":candidates.iter().map(|x|x.cumulative).collect::<Vec<_>>(),
                "success":candidates.iter().map(|x|x.last.success).collect::<Vec<_>>()}),
                    );
                    action
                }
            };
            let mut feedback = Vec::new();
            let nominal = if pads.is_empty() {
                None
            } else {
                Some(action.clone())
            };
            for pad in &mut pads {
                let u = &mut action[pad.joint];
                let armed = count > 0 && pad.direction * (*u - pad.threshold) >= 0.;
                let reading = pad
                    .servo
                    .update(previous[pad.part], stride as f64 * t.dt, armed)?;
                *u += pad.direction * reading.offset;
                feedback.push([
                    reading.normal,
                    reading.shear,
                    reading.requested,
                    reading.offset,
                ]);
            }
            let mut reward = None;
            let hits = if let Some(task) = &mut task {
                let (tr, hits) = task.step(&mut runtime, &action)?;
                reward = Some(tr.reward);
                total += tr.reward;
                if tr.success {
                    outcome = "terminated"
                } else if tr.truncated {
                    outcome = "truncated"
                }
                hits
            } else {
                let epoch = runtime.epoch();
                runtime.control_interval(
                    &action,
                    None,
                    stride,
                    epoch,
                    (count + 1) * stride as u64 - 1,
                )?
            };
            count += 1;
            let w = runtime.world();
            let (q, v) = coordinates(w);
            let tick = w.state.tick;
            let mut force = vec![[0.; 3]; t.labels.len()];
            for hit in &w.contacts {
                for k in 0..3 {
                    let component = hit.impulse[k] / t.dt;
                    force[hit.a][k] -= component;
                    force[hit.b][k] += component;
                }
            }
            row = json!({"tick":tick,"time":t.dt*tick as f64,"action":action,"qpos":q,"qvel":v,"ncon":w.contacts.len(),
          "reward":reward,"terminated":outcome=="terminated","truncated":outcome=="truncated",
          "part_force":force,"part_impulse":hits.iter().map(|x|x.impulse).collect::<Vec<_>>(),
          "part_first":hits.iter().map(|x|x.first.map_or(-1,i64::from)).collect::<Vec<_>>(),
          "part_steps":hits.iter().map(|x|x.active_steps).collect::<Vec<_>>()});
            if let Some(base) = nominal {
                row["nominal_action"] = json!(base);
                row["feedback"] = json!(feedback);
                for (dst, hit) in previous.iter_mut().zip(&hits) {
                    *dst = hit.impulse.map(|x| x / (t.dt * stride as f64));
                }
            }
            if let Some(p) = proposal {
                row["proposal"] = p
            }
        }
        if let Some(s) = sensors {
            s.finish()?
        }
        if let Some(mut f) = log {
            f.flush()?
        }
        let summary = json!({"run":self.key,"index":index,"attempt":attempt,"steps":count,"outcome":outcome,
        "return":if task.is_some(){Some(total)}else{None},"files":self.files(&tmp)?});
        save(
            &tmp.join("episode.json"),
            &serde_json::to_vec_pretty(&summary)?,
        )?;
        fs::rename(tmp, target)?;
        Ok(true)
    }
}
pub fn run(mut args: impl Iterator<Item = OsString>) -> R<()> {
    let input = args.next().ok_or(HELP)?;
    if input == "--help" || input == "-h" {
        println!("{HELP}");
        return Ok(());
    }
    let root = PathBuf::from(args.next().ok_or(HELP)?);
    let mut seed = 0u64;
    let mut n = 0usize;
    let mut workers = 4usize;
    let mut frames = false;
    let mut ordinal = None;
    let mut visual = false;
    let mut studio = false;
    let mut resume = false;
    let mut stride = None;
    let mut actions = None;
    let mut imitation = None;
    let mut servo = Value::Null;
    let mut policy = None;
    let mut shooting = false;
    let mut seen = std::collections::HashSet::new();
    while let Some(arg) = args.next() {
        if !seen.insert(arg.clone()) {
            return Err(HELP.into());
        }
        let mut value = || args.next().ok_or(HELP);
        match arg.to_str().ok_or(HELP)? {
            "--seed" => seed = value()?.to_str().ok_or(HELP)?.parse()?,
            "--episodes" => n = value()?.to_str().ok_or(HELP)?.parse()?,
            "--workers" => workers = value()?.to_str().ok_or(HELP)?.parse()?,
            "--cuda" if ordinal.is_none() => {
                ordinal = Some(value()?.to_str().ok_or(HELP)?.parse::<i32>()?)
            }
            "--frames" => frames = true,
            "--visual" => visual = true,
            "--studio" => studio = true,
            "--resume" => resume = true,
            "--servo" => {
                servo = serde_json::from_slice(&fs::read(value()?)?)?;
                if !servo.is_array() {
                    return Err("invalid servo file".into());
                }
            }
            "--imitation" => imitation = Some(PathBuf::from(value()?)),
            "--actions" => actions = Some(value()?),
            "--stride" => stride = Some(value()?.to_str().ok_or(HELP)?.parse::<usize>()?),
            "--policy" => policy = Some(PathBuf::from(value()?)),
            "--shooting" => shooting = true,
            _ => return Err(HELP.into()),
        }
    }
    if !(1..=64).contains(&workers)
        || !(1..=1_000_000).contains(&n)
        || (!frames && (visual || studio || ordinal.is_some()))
        || (imitation.is_some() as u8
            + actions.is_some() as u8
            + shooting as u8
            + policy.is_some() as u8
            > 1)
        || (actions.is_none() && (stride.is_some() || !servo.is_null()))
    {
        return Err(HELP.into());
    }
    let raw = fs::read_to_string(input)?;
    let (mode, controller) = if let Some(path) = imitation {
        let model = imitate::Model::load(&path)?;
        let spec = json!({"type":"replay","planner":"imitation","stride":model.stride,"sha256":model.digest});
        (Mode::Imitation(model), spec)
    } else if let Some(path) = actions {
        let bytes = fs::read(path)?;
        let stride = stride.unwrap_or(1);
        (
            Mode::Replay(serde_json::from_slice(&bytes)?, stride),
            json!({"type":"replay","servo":servo,"stride":stride,"sha256":hash(&bytes)}),
        )
    } else if let Some(path) = policy {
        let data = fs::read(path.join("policy.emb"))?;
        let report: Value = serde_json::from_slice(&fs::read(path.join("report.json"))?)?;
        if report["policy_sha256"] != hash(&data) {
            return Err("policy checksum mismatch".into());
        }
        (
            Mode::Policy(Policy::decode(&data)?, report["contract"].clone()),
            json!({"type":"ppo","sha256":hash(&data),"contract":report["contract"]}),
        )
    } else if shooting {
        (Mode::Shooting, json!({"type":"shooting","lookahead":8}))
    } else {
        (Mode::Goal, json!({"type":"goal"}))
    };
    let gpu = ordinal
        .map(emb_cuda::CudaCamera::new)
        .transpose()?
        .map(std::sync::Arc::new);
    let mut config = json!({"schema":"emb.generate.v1","family_sha256":hash(raw.as_bytes()),"binary_sha256":file_hash(&std::env::current_exe()?)?,
    "seed":seed,"episodes":n,"controller":controller,"frames":frames,"visual":visual,"studio":studio});
    if let Some(d) = &gpu {
        config["camera_gpu"] = json!({"ordinal":ordinal,"device":d.stats()?.0});
    }
    let key = hash(config.to_string().as_bytes());
    let manifest = root.join("run.json");
    let manifest_bytes = serde_json::to_vec_pretty(&json!({"key":key,"config":config}))?;
    if resume {
        if fs::read(manifest)? != manifest_bytes {
            return Err("different run configuration or binary".into());
        }
    } else {
        fs::create_dir(&root)?;
        save(&manifest, &manifest_bytes)?;
    }
    let run = Run {
        gpu,
        servo,
        raw,
        mode,
        seed,
        frames,
        visual,
        studio,
        root,
        key,
    };
    let next = AtomicUsize::new(0);
    let written = AtomicUsize::new(0);
    let result: Result<(), String> = std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        for _ in 0..workers.min(n) {
            jobs.push(
                std::thread::Builder::new()
                    .spawn_scoped(scope, || -> Result<(), String> {
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= n {
                                return Ok(());
                            }
                            match run.episode(i) {
                                Ok(true) => {
                                    written.fetch_add(1, Ordering::Relaxed);
                                }
                                Ok(false) => {}
                                Err(e) => {
                                    next.store(n, Ordering::Relaxed);
                                    return Err(format!("episode {i}: {e}"));
                                }
                            }
                        }
                    })
                    .map_err(|e| e.to_string())?,
            );
        }
        for j in jobs {
            j.join().map_err(|_| "episode worker stopped")??
        }
        Ok(())
    });
    result?;
    let mut index = Vec::with_capacity(n);
    for i in 0..n {
        let f = run.root.join(format!("episode-{i:06}/episode.json"));
        index.push(file_hash(&f)?);
    }
    let data = serde_json::to_vec(
        &json!({"key":run.key,"run_sha256":hash(&manifest_bytes),"episode_sha256":index}),
    )?;
    let dst = run.root.join("complete.json");
    if dst.try_exists()? {
        if fs::read(&dst)? != data {
            return Err("completion manifest mismatch".into());
        }
    } else {
        let tmp = run.stage(n);
        save(&tmp, &data)?;
        fs::rename(tmp, dst)?;
    }
    let created = written.into_inner();
    println!(
        "{}",
        json!({"episodes":n,"workers":workers.min(n),"written":created,"reused":n-created,"run":run.key})
    );
    Ok(())
}
