//! Loopback editor and deterministic playback hosted by the native CLI.
#[cfg(feature = "research")]
use crate::generate::imitate::Model;
#[cfg(feature = "research")]
use emb_agent::ppo::Policy;
use emb_dynamics::camera::{orbit::Orbit, Image};
#[cfg(feature = "research")]
use emb_runtime::training::{Layout, TrackingControl, HORIZON, STRIDE};
use emb_world::{edit, native::coordinates, scene, visual};
use serde_json::{json, Value};
#[cfg(feature = "research")]
use std::path::PathBuf;
use std::{ffi::OsString, fs};
#[cfg(not(feature = "research"))]
const STRIDE: usize = 10;
#[cfg(not(feature = "research"))]
const HORIZON: usize = 32;
#[cfg(feature = "research")]
mod lab;
mod server;
type R<T> = Result<T, Box<dyn std::error::Error>>;
#[cfg(not(feature = "research"))]
const HELP:&str="emb studio --core2 [--cuda-physics N] [--open]\nemb studio SCENE.json [--port 8121] [--cuda auto|N] [--cuda-physics N] [--open] [--actions FILE --stride N]";
#[cfg(feature = "research")]
const HELP: &str =
    "emb studio --core2 [--cuda-physics N] [--open]\nemb studio SCENE.json [--port 8121] [--cuda auto|N] [--cuda-physics N] [--open] [--actions FILE --stride N | --imitation DIR | --policy DIR]";
fn builtin(id: &str) -> R<&'static str> {
    match id {
        "stage" => Ok(include_str!("../../../../examples/inspection-stage.json")),
        "transfer" => Ok(include_str!("../../../../examples/transfer.json")),
        "hinge" => Ok(include_str!("../../../../examples/three-hinge.json")),
        "linear" => Ok(include_str!("../../../../examples/linear.json")),
        _ => Err("unknown built-in scene".into()),
    }
}
enum Driver {
    Desktop,
    Manual(usize),
    Replay(Vec<Vec<f64>>, usize),
    #[cfg(feature = "research")]
    Learned(Model),
    #[cfg(feature = "research")]
    Policy(Policy, Value),
}
struct View {
    ordinal: Option<i32>,
    solver: Option<emb_cuda::physics::ContactBatch>,
    dirty: bool,
    raw: String,
    doc: Value,
    t: scene::Scene,
    skin: Option<visual::Visuals>,
    rgb: Vec<[f64; 3]>,
    finish: Vec<[f64; 2]>,
    #[cfg(feature = "research")]
    ids: Vec<usize>,
    start: emb_dynamics::contact::World,
    row: Value,
    history: Vec<Vec<f64>>,
    at: usize,
}
fn orbit(v: &Value) -> R<Orbit> {
    let cam = serde_json::from_value(v["cam"].clone())?;
    Ok(if v["focus"].is_null() {
        Orbit::new(cam)?
    } else {
        Orbit::focused(cam, serde_json::from_value(v["focus"].clone())?)?
    })
}
impl View {
    fn fit(&self, v: &Value) -> R<Value> {
        let body: Option<String> = serde_json::from_value(v["body"].clone())?;
        let mut bounds = self.t.world.part_bounds();
        let labels = if let Some(skin) = &self.skin {
            bounds.extend(skin.rig.surface_bounds(&self.t.world)?);
            &skin.labels
        } else {
            &self.t.labels
        };
        if bounds.len() != labels.len() {
            return Err("geometry label mismatch".into());
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for ((name, _), b) in labels.iter().zip(bounds) {
            if body.as_ref().is_some_and(|id| id != name) {
                continue;
            }
            for k in 0..3 {
                lo[k] = lo[k].min(b[0][k]);
                hi[k] = hi[k].max(b[1][k]);
            }
        }
        if !lo.iter().all(|x| x.is_finite()) {
            return Err("no geometry to frame".into());
        }
        let focus: [f64; 3] = std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]));
        let distance =
            (1.8 * (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f64>().sqrt()).clamp(0.01, 100.);
        Ok(json!({"focus":focus,"distance":distance}))
    }
    fn new(
        raw: String,
        driver: &Driver,
        ordinal: Option<i32>,
        previous: Option<&emb_cuda::physics::ContactBatch>,
    ) -> R<Self> {
        let t = scene::compile(raw.as_bytes())?;
        let doc: Value = serde_json::from_str(&raw)?;
        if doc["bodies"].as_array().map_or(true, Vec::is_empty) {
            return Err("Studio needs at least one scene body".into());
        }
        let crate::simulate::Palette {
            colors: rgb,
            finishes: finish,
            visuals: skin,
        } = crate::simulate::palette(&doc, &t, true, true)?;
        let ids: Vec<usize> = match driver {
            Driver::Desktop => {
                if let Some(goal) = doc["task"].get("goal") {
                    if !t
                        .world
                        .valid_target(&serde_json::from_value::<Vec<f64>>(goal.clone())?)
                    {
                        return Err("invalid scene goal".into());
                    }
                }
                vec![]
            }
            #[cfg(feature = "research")]
            Driver::Policy(p, expected) => {
                let layout = Layout::read(&t)?;
                if crate::ppo::contract(&layout) != *expected {
                    return Err("edited scene violates policy layout".into());
                }
                let target: Vec<f64> = serde_json::from_value(doc["task"]["goal"].clone())?;
                TrackingControl::new(&layout, &target, p)?;
                vec![]
            }
            #[cfg(feature = "research")]
            Driver::Learned(m) => m.bind(&t, &doc)?,
            Driver::Replay(rows, _)
                if rows.is_empty() || rows.iter().any(|r| !t.world.valid_target(r)) =>
            {
                return Err("invalid replay".into())
            }
            _ => vec![],
        };
        #[cfg(not(feature = "research"))]
        let _ = ids;
        let start = t.world.clone();
        let mut row = Self::initial(&start);
        row["sensors"] = t.sensors.sample(&start, t.dt);
        let solver = ordinal
            .map(|id| match previous {
                Some(batch) => batch.rebuild(&[&start], 1),
                None => emb_cuda::physics::ContactBatch::new(id, &[&start], 1),
            })
            .transpose()?;
        Ok(Self {
            solver,
            ordinal,
            dirty: false,
            raw,
            doc,
            t,
            skin,
            rgb,
            finish,
            #[cfg(feature = "research")]
            ids,
            start,
            row,
            history: vec![],
            at: 0,
        })
    }
    fn initial(w: &emb_dynamics::contact::World) -> Value {
        let (q, v) = coordinates(w);
        json!({"tick":0,"qpos":q,"qvel":v,"ncon":0})
    }
    fn render(
        &self,
        view: &Value,
        point: Option<[f64; 2]>,
        gpu: Option<&emb_cuda::CudaCamera>,
    ) -> R<(usize, usize, Image)> {
        let orbit = orbit(view)?;
        let intrinsics = point.map(|uv| orbit.pixel(uv)).transpose()?;
        let mut c = orbit.camera;
        let quality = view["quality"] == true;
        if let Some(k) = intrinsics {
            c.width = 1;
            c.height = 1;
            c.intrinsics = k;
        } else if view["draft"] == true {
            c.width = (c.width / 3).max(1);
            c.height = (c.height / 3).max(1);
            let f = c.height as f64 / (2. * (std::f64::consts::PI / 8.).tan());
            c.intrinsics = [
                f,
                f,
                (c.width - 1) as f64 * 0.5,
                (c.height - 1) as f64 * 0.5,
            ];
        }
        let rig = self.skin.as_ref().filter(|_| view["collision"] != true);
        let n = rig.map_or(self.t.labels.len(), |v| v.labels.len());
        let shade = view["flat"] != true && point.is_none();
        let materials = shade.then_some(&self.finish[..n]);
        let samples = if shade && quality {
            16
        } else if shade && view["draft"] != true {
            4
        } else {
            1
        };
        let cables = if point.is_none() && view["collision"] != true {
            self.t.world.cable_segments()
        } else {
            Vec::new()
        };
        let mut img = if let Some(device) = gpu {
            device.capture(
                &c,
                &self.t.world,
                &self.rgb[..n],
                materials,
                samples,
                rig.map(|v| &v.rig),
                None,
                cables.is_empty(),
            )?
        } else {
            let workers = if point.is_some() {
                1
            } else {
                std::thread::available_parallelism()
                    .map_or(4, usize::from)
                    .min(12)
            };
            c.capture(
                &self.t.world,
                &self.rgb[..n],
                materials,
                workers,
                samples,
                rig.map(|v| v.rig.as_ref()),
            )?
        };
        draw_cables(&c, &mut img, &cables);
        Ok((c.width, c.height, img))
    }
    fn pick(&self, v: &Value) -> R<Value> {
        let uv = serde_json::from_value(v["uv"].clone())?;
        let (_, _, img) = self.render(v, Some(uv), None)?;
        let slot = u16::from_le_bytes(img.ids[..2].try_into()?) as usize;
        if slot == 0 {
            return Ok(json!({"hit":false}));
        }
        let labels = self.skin.as_ref().map_or(&self.t.labels, |s| &s.labels);
        let selected = self
            .skin
            .as_ref()
            .and_then(|s| s.source_parts.get(slot - 1))
            .copied()
            .flatten()
            .unwrap_or(slot - 1);
        let (body, part) = labels.get(selected).ok_or("bad pick index")?;
        let z = f32::from_le_bytes(img.depth[..4].try_into()?) as f64;
        let end = if v["end"].is_null() {
            uv
        } else {
            serde_json::from_value(v["end"].clone())?
        };
        let [point, delta] = orbit(v)?.translate(
            uv,
            end,
            z,
            v["axis"].as_str().unwrap_or("screen"),
            v["snap"].as_f64().unwrap_or(0.),
        )?;
        Ok(
            json!({"hit":true,"body":body,"part":part,"point":point,"delta":delta,"visual":selected>=self.t.labels.len()}),
        )
    }
    fn goto(&mut self, to: usize, driver: &Driver, manual: Option<Vec<f64>>) -> R<()> {
        let stride = match driver {
            #[cfg(feature = "research")]
            Driver::Learned(m) => m.stride,
            Driver::Desktop => STRIDE,
            #[cfg(feature = "research")]
            Driver::Policy(..) => STRIDE,
            Driver::Manual(n) | Driver::Replay(_, n) => *n,
        };
        let desktop = if matches!(driver, Driver::Desktop) {
            if to > HORIZON {
                return Err("end of servo rollout".into());
            }
            self.doc["task"]
                .get("goal")
                .cloned()
                .map(serde_json::from_value::<Vec<f64>>)
                .transpose()?
                .unwrap_or_else(|| self.start.state.q.clone())
        } else {
            vec![]
        };
        #[cfg(feature = "research")]
        let control = if let Driver::Policy(p, _) = driver {
            if to > HORIZON {
                return Err("end of policy rollout".into());
            }
            let target: Vec<f64> = serde_json::from_value(self.doc["task"]["goal"].clone())?;
            let layout = Layout {
                joints: self.t.joints.clone(),
                limits: self.start.drive_limits(),
                dt: self.t.dt,
            };
            Some(TrackingControl::new(&layout, &target, p)?)
        } else {
            None
        };
        let from = if to < self.at || self.dirty {
            0
        } else {
            self.at
        };
        if to > 100000
            || (to - from) * stride > 100000
            || (manual.is_some() && (!matches!(driver, Driver::Manual(_)) || to != self.at + 1))
        {
            return Err("invalid seek or command".into());
        }
        let mut w = if from == 0 {
            self.start.clone()
        } else {
            self.t.world.clone()
        };
        let mut row = if from == 0 {
            Self::initial(&w)
        } else {
            self.row.clone()
        };
        // A failed seek must never promote partial device state to the next request.
        if let Some(gpu) = &mut self.solver {
            self.dirty = true;
            if from == 0 {
                gpu.reset()?;
            }
        }
        for i in from..to {
            let u = match driver {
                #[cfg(feature = "research")]
                Driver::Policy(..) => control.as_ref().ok_or("policy not bound")?.action(&w)?,
                Driver::Desktop => desktop.clone(),
                Driver::Replay(rows, _) => rows.get(i).ok_or("end of recording")?.clone(),
                #[cfg(feature = "research")]
                Driver::Learned(m) => m.act(i, &row, &self.ids)?,
                Driver::Manual(_) => manual
                    .as_ref()
                    .filter(|_| i == self.at)
                    .or_else(|| self.history.get(i))
                    .ok_or("no recorded action")?
                    .clone(),
            };
            if !w.valid_target(&u) {
                return Err("invalid actuator target or range".into());
            }
            let hits = if let Some(gpu) = &mut self.solver {
                // Imitation observes integrated impulses, not only the last contact.
                let mut hits = vec![[0.; 3]; w.part_count()];
                for _ in 0..stride {
                    let row = gpu.step_full(std::slice::from_ref(&u), 1)?;
                    w.sync_device(&row, 1)?;
                    for hit in &w.contacts {
                        for (k, d) in hit.impulse.iter().enumerate() {
                            hits[hit.a][k] -= d;
                            hits[hit.b][k] += d;
                        }
                    }
                }
                if hits.iter().flatten().any(|x| !x.is_finite()) {
                    return Err("nonfinite impulse".into());
                }
                hits
            } else {
                w.control_interval(&u, None, stride)?
                    .into_iter()
                    .map(|x| x.impulse)
                    .collect::<Vec<_>>()
            };
            let (q, v) = coordinates(&w);
            row = json!({"tick":w.state.tick,"time":w.state.tick as f64*self.t.dt,"action":u,
        "qpos":q,"qvel":v,"ncon":w.contacts.len(),"part_impulse":hits});
        }
        if let Some(u) = manual {
            self.history.truncate(self.at);
            self.history.push(u)
        }
        self.dirty = false;
        self.at = to;
        row["sensors"] = self.t.sensors.sample(&w, self.t.dt);
        self.t.world = w;
        self.row = row;
        Ok(())
    }
}
struct Studio {
    desktop_mode: bool,
    #[cfg(feature = "research")]
    lab: lab::Lab,
    gpu: Option<emb_cuda::CudaCamera>,
    view: View,
    driver: Driver,
    undo: Vec<String>,
    redo: Vec<String>,
    rev: u64,
}
impl Studio {
    fn state(&self, full: bool) -> Value {
        let v = &self.view;
        let (driver, len) = match &self.driver {
            Driver::Desktop => ("servo", HORIZON),
            Driver::Manual(_) => ("manual", v.history.len()),
            Driver::Replay(rows, _) => ("actions", rows.len()),
            #[cfg(feature = "research")]
            Driver::Learned(m) => ("imitation", m.phases.len()),
            #[cfg(feature = "research")]
            Driver::Policy(p, _) => (if p.residual() { "residual" } else { "ppo" }, HORIZON),
        };
        let mut state = json!({"physics":if v.solver.is_some(){"cuda"}else{"cpu"},"physics_device":v.ordinal,"rev":self.rev,"at":v.at,"length":len,"driver":driver,"row":v.row,"undo":self.undo.len(),"redo":self.redo.len(),"joints":v.t.joints});
        state["desktop"] = json!(self.desktop_mode);
        state["tracking"] = json!(matches!(driver, "servo" | "residual" | "ppo"));
        if full {
            #[cfg(feature = "research")]
            {
                state["scene_sha256"] = json!(crate::ppo::digest(v.raw.as_bytes()));
            }
            state["scene"] = v.doc.clone();
            if let Some((name, uploads, bytes)) = self.gpu.as_ref().and_then(|d| d.stats().ok()) {
                state["cuda"] = json!({"device":name,"uploads":uploads,"allocated_bytes":bytes});
            }
        }
        state
    }
    fn action(&mut self, op: &str, v: &Value) -> R<Value> {
        if op == "/state" {
            return Ok(self.state(true));
        }
        #[cfg(feature = "research")]
        if matches!(op, "/lab" | "/checkpoint" | "/cancel") {
            return self.lab_request(op, v);
        }
        if v["rev"] != self.rev {
            return Err("stale state, reload".into());
        }
        match op {
            #[cfg(feature = "research")]
            "/train" | "/control" => return self.lab_request(op, v),
            "/inspect" => {
                let name = v["body"].as_str().ok_or("expected body")?;
                let b = self.view.doc["bodies"]
                    .as_array()
                    .ok_or("expected bodies")?
                    .iter()
                    .find(|b| b["id"] == name)
                    .ok_or("unknown body")?;
                let (m, c, t) =
                    scene::properties(b, b["parts"].as_array().ok_or("expected parts")?)?;
                return Ok(
                    json!({"mass":m,"com":c,"inertia":t,"measured":b.get("inertial").is_some()}),
                );
            }
            "/fit" => return self.view.fit(v),
            "/pick" => return self.view.pick(v),
            "/seek" => {
                let to = serde_json::from_value(v["to"].clone())?;
                let manual = serde_json::from_value(v["action"].clone())?;
                self.view.goto(to, &self.driver, manual)?;
            }
            "/load" | "/edit" | "/undo" | "/redo" => {
                let raw = match op {
                    "/load" if matches!(self.driver, Driver::Desktop) => {
                        if let Some(id) = v["builtin"].as_str() {
                            builtin(id)?.to_owned()
                        } else if v["scene"].is_object() {
                            v["scene"].to_string()
                        } else {
                            return Err("expected an Engine JSON scene".into());
                        }
                    }
                    "/load" => return Err("scene loading requires desktop mode".into()),
                    "/edit" => edit::edit(&self.view.raw, &json!({"ops":v["ops"]}).to_string())?.0,
                    "/undo" => self.undo.last().ok_or("nothing to undo")?.clone(),
                    _ => self.redo.last().ok_or("nothing to redo")?.clone(),
                };
                let next = View::new(
                    raw,
                    &self.driver,
                    self.view.ordinal,
                    self.view.solver.as_ref(),
                )?;
                let prev = std::mem::replace(&mut self.view, next).raw;
                if op == "/undo" {
                    self.undo.pop();
                    self.redo.push(prev)
                } else {
                    if op == "/redo" {
                        self.redo.pop();
                    } else {
                        self.redo.clear()
                    }
                    self.undo.push(prev);
                    while self.undo.len() > 32
                        || self.undo.iter().map(String::len).sum::<usize>() > 64 * 1024 * 1024
                    {
                        self.undo.remove(0);
                    }
                }
            }
            _ => return Err("unknown operation".into()),
        }
        self.rev += 1;
        Ok(self.state(op != "/seek"))
    }
}
pub fn desktop(mut args: impl Iterator<Item = OsString>) -> R<()> {
    let mut open = false;
    let mut port = 0u16;
    let mut cuda = None;
    let mut ordinal = None;
    while let Some(k) = args.next() {
        if k == "--open" {
            open = true;
            continue;
        }
        let v = args.next().ok_or("missing desktop argument")?;
        match k.to_str() {
            Some("--port") => port = v.to_str().ok_or("invalid port")?.parse()?,
            Some("--cuda") => cuda = Some(v),
            Some("--cuda-physics") => ordinal = Some(v.to_str().ok_or("invalid device")?.parse()?),
            _ => return Err("unknown desktop argument".into()),
        }
    }
    launch(
        builtin("stage")?.to_owned(),
        Driver::Desktop,
        port,
        open,
        cuda,
        ordinal,
    )
}
pub fn run(mut args: impl Iterator<Item = OsString>) -> R<()> {
    let file = args.next().ok_or(HELP)?;
    if file == "--help" {
        println!("{HELP}");
        return Ok(());
    }
    let mut port = 8121u16;
    let mut stride = None;
    let mut actions = None;
    #[cfg(feature = "research")]
    let mut model = None;
    #[cfg(feature = "research")]
    let mut policy = None;
    let mut cuda = None;
    let mut ordinal = None;
    let mut open = false;
    while let Some(k) = args.next() {
        if k == "--open" {
            open = true;
            continue;
        }
        let v = args.next().ok_or(HELP)?;
        match k.to_str().ok_or(HELP)? {
            "--cuda-physics" if ordinal.is_none() => {
                ordinal = Some(v.to_str().ok_or(HELP)?.parse::<i32>()?)
            }
            "--cuda" if cuda.is_none() => cuda = Some(v),
            "--port" => port = v.to_str().ok_or(HELP)?.parse()?,
            "--stride" => stride = Some(v.to_str().ok_or(HELP)?.parse::<usize>()?),
            "--actions" => actions = Some(v),
            #[cfg(feature = "research")]
            "--policy" if policy.is_none() => policy = Some(PathBuf::from(v)),
            #[cfg(feature = "research")]
            "--imitation" => model = Some(PathBuf::from(v)),
            _ => return Err(HELP.into()),
        }
    }
    #[cfg(feature = "research")]
    if (model.is_some() || policy.is_some())
        && (actions.is_some() || stride.is_some() || (model.is_some() && policy.is_some()))
    {
        return Err(HELP.into());
    }
    let n = stride.unwrap_or(10);
    if !(1..=100000).contains(&n) {
        return Err("invalid stride".into());
    }
    // Direct Core 2 session. No legacy scene or contact context is created.
    if file == "--core2" {
        if actions.is_some() || stride.is_some() || cuda.is_some() {
            return Err("Core 2 accepts --cuda-physics, --open and --port".into());
        }
        #[cfg(feature = "research")]
        if model.is_some() || policy.is_some() {
            return Err("unsupported Core 2 policy".into());
        }
        return server::native(
            port,
            open,
            include_str!("../../../../examples/core2-servo.xml").into(),
            ordinal,
        );
    }
    let path = std::path::Path::new(&file);
    let direct = actions.is_none()
        && stride.is_none()
        && cuda.is_none()
        && path
            .extension()
            .and_then(|x| x.to_str())
            .is_some_and(|x| matches!(x, "xml" | "mjcf"));
    #[cfg(feature = "research")]
    let direct = direct && model.is_none() && policy.is_none();
    if direct && fs::metadata(path)?.len() <= 4 * 1024 * 1024 {
        let xml = fs::read_to_string(path)?;
        if emb_world::mjcf::compile_core2(&xml).is_ok() {
            return server::native(port, open, xml, ordinal);
        }
    }
    let raw = emb_world::mjcf::read_scene(file)?;
    let playback = || -> R<Driver> {
        Ok(if let Some(path) = actions {
            Driver::Replay(serde_json::from_slice(&fs::read(path)?)?, n)
        } else {
            Driver::Manual(n)
        })
    };
    #[cfg(not(feature = "research"))]
    let driver = playback()?;
    #[cfg(feature = "research")]
    let driver = if let Some(dir) = policy {
        let (p, contract, _) =
            crate::ppo::checkpoint(&dir, &Layout::read(&scene::compile(raw.as_bytes())?)?)?;
        Driver::Policy(p, contract)
    } else if let Some(p) = model {
        Driver::Learned(Model::load(&p)?)
    } else {
        playback()?
    };
    launch(raw, driver, port, open, cuda, ordinal)
}
fn launch(
    raw: String,
    driver: Driver,
    port: u16,
    open: bool,
    cuda: Option<OsString>,
    ordinal: Option<i32>,
) -> R<()> {
    let view = View::new(raw, &driver, ordinal, None)?;
    let gpu = match cuda {
        None => None,
        Some(s) if s == "auto" => match emb_cuda::CudaCamera::new(0) {
            Ok(device) => Some(device),
            Err(e) => {
                eprintln!("CUDA unavailable, rendering on CPU: {e}");
                None
            }
        },
        Some(s) => Some(emb_cuda::CudaCamera::new(s.to_str().ok_or(HELP)?.parse()?)?),
    };
    if let Some(d) = &gpu {
        eprintln!("CUDA camera: {}", d.stats()?.0);
    }
    server::serve(
        port,
        open,
        Studio {
            desktop_mode: matches!(driver, Driver::Desktop),
            gpu,
            view,
            driver,
            undo: vec![],
            redo: vec![],
            rev: 0,
            #[cfg(feature = "research")]
            lab: lab::Lab::default(),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn studio() -> Studio {
        let driver = Driver::Manual(10);
        let view = View::new(
            include_str!("../../../../examples/linear.json").into(),
            &driver,
            None,
            None,
        )
        .unwrap();
        Studio {
            desktop_mode: false,
            gpu: None,
            driver,
            view,
            undo: vec![],
            redo: vec![],
            rev: 0,
            #[cfg(feature = "research")]
            lab: lab::Lab::default(),
        }
    }
    #[test]
    fn rewind_fork_and_reject_stale() {
        let mut s = studio();
        let step = json!({"rev":0,"to":1,"action":[0.2]});
        let original = s.action("/seek", &step).unwrap();
        assert_eq!(original["row"]["tick"], 10);
        assert!(s.action("/seek", &step).is_err());
        assert!(s
            .action("/seek", &json!({"rev":1,"to":2,"action":[100000.]}))
            .is_err());
        assert_eq!(s.state(false), original);
        s.action("/seek", &json!({"rev":1,"to":0})).unwrap();
        let replay = s.action("/seek", &json!({"rev":2,"to":1})).unwrap();
        assert_eq!(original["row"], replay["row"]);
        s.action("/seek", &json!({"rev":3,"to":0})).unwrap();
        let fork = s
            .action("/seek", &json!({"rev":4,"to":1,"action":[0.1]}))
            .unwrap();
        assert_ne!(original["row"]["qpos"], fork["row"]["qpos"]);
        assert_eq!(s.view.history.len(), 1);
    }
    #[test]
    fn changes_validate_before_publish() {
        let mut s = studio();
        let start = s.state(true);
        let ops = json!([{"op":"part","body":"payload","part":"disc","value":{"finish":"coat"}}]);
        let next = s.action("/edit", &json!({"rev":0,"ops":ops})).unwrap();
        assert_ne!(next["scene"], start["scene"]);
        assert!(s
            .action(
                "/edit",
                &json!({"rev":1,"ops":[{"op":"remove_body","body":"absent"}]})
            )
            .is_err());
        assert_eq!(next, s.state(true));
        let prior = s.action("/undo", &json!({"rev":1})).unwrap();
        assert_eq!(prior["scene"], start["scene"]);
        assert_eq!(
            s.action("/redo", &json!({"rev":2})).unwrap()["scene"],
            next["scene"]
        );
        assert!(s.action("/edit", &json!({"rev":2,"ops":ops})).is_err());
    }
}

// Studio-only transmission overlay. Depth-test against the optical
// depth plane without changing the sensor, selection or training data.
fn draw_cables(c: &emb_dynamics::camera::Camera, img: &mut Image, paths: &[[[f64; 3]; 2]]) {
    if paths.is_empty() || img.depth.len() != 4 * c.width * c.height {
        return;
    }
    let [fx, fy, cx, cy] = c.intrinsics;
    let project = |x: [f64; 3]| {
        let [u, v, z] = c
            .axes
            .map(|d| (0..3).map(|i| d[i] * (x[i] - c.origin[i])).sum::<f64>());
        [cx + fx * u / z, cy + fy * v / z, z]
    };
    for [p, q] in paths {
        let [x, y, z] = project(*p);
        let [u, v, w] = project(*q);
        if ![x, y, z, u, v, w].iter().all(|k| k.is_finite()) || z < 0.001 || w < 0.001 {
            continue;
        }
        let dx = u - x;
        let dy = v - y;
        let len2 = dx * dx + dy * dy;
        let bound = |a: f64, b: f64, n: usize| {
            ((a.min(b) - 5.).max(0.) as usize)..(((a.max(b) + 6.) as usize).min(n))
        };
        for j in bound(y, v, c.height) {
            for i in bound(x, u, c.width) {
                let a = i as f64 - x;
                let b = j as f64 - y;
                let t = ((a * dx + b * dy) / len2.max(1e-10)).clamp(0., 1.);
                let dist = ((a - t * dx).powi(2) + (b - t * dy).powi(2)).sqrt();
                let radius = if t == 0. || t == 1. { 3. } else { 1.6 };
                let alpha = (radius + 0.5 - dist).clamp(0., 1.);
                if alpha <= 0. {
                    continue;
                }
                let k = j * c.width + i;
                let depth =
                    f32::from_le_bytes(img.depth[k * 4..k * 4 + 4].try_into().unwrap()) as f64;
                if depth > 0. && 1. / ((1. - t) / z + t / w) > depth + 0.001 {
                    continue;
                }
                let color = if dist < 0.8 {
                    [255., 206., 101.]
                } else {
                    [188., 104., 27.]
                };
                for (pixel, target) in img.rgb[k * 3..k * 3 + 3].iter_mut().zip(color) {
                    *pixel = (*pixel as f64 * (1. - alpha) + alpha * target).round() as u8;
                }
            }
        }
    }
}
