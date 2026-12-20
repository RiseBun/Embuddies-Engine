//! Loopback editor and deterministic playback hosted by the native CLI.
use crate::generate::imitate::Model;
use emb_dynamics::camera::{orbit::Orbit, Image};
use emb_world::{edit, native::coordinates, scene, visual};
use serde_json::{json, Value};
use std::{ffi::OsString, fs, path::PathBuf};
mod server;
type R<T> = Result<T, Box<dyn std::error::Error>>;
const HELP: &str =
    "emb studio SCENE.json [--port 8121] [--cuda auto|N] [--open] [--actions FILE --stride N | --imitation DIR]";
enum Driver {
    Manual(usize),
    Replay(Vec<Vec<f64>>, usize),
    Learned(Model),
}
struct View {
    raw: String,
    doc: Value,
    t: scene::Scene,
    skin: Option<visual::Visuals>,
    rgb: Vec<[f64; 3]>,
    finish: Vec<[f64; 2]>,
    ids: Vec<usize>,
    start: emb_dynamics::contact::World,
    row: Value,
    history: Vec<Vec<f64>>,
    at: usize,
}
impl View {
    fn new(raw: String, driver: &Driver) -> R<Self> {
        let t = scene::compile(raw.as_bytes())?;
        let doc: Value = serde_json::from_str(&raw)?;
        let crate::simulate::Palette {
            colors: rgb,
            finishes: finish,
            visuals: skin,
        } = crate::simulate::palette(&doc, &t, true, true)?;
        let ids = match driver {
            Driver::Learned(m) => m.bind(&t, &doc)?,
            Driver::Replay(rows, _)
                if rows.is_empty() || rows.iter().any(|r| !t.world.valid_target(r)) =>
            {
                return Err("invalid replay".into())
            }
            _ => vec![],
        };
        let start = t.world.clone();
        let row = Self::initial(&start);
        Ok(Self {
            raw,
            doc,
            t,
            skin,
            rgb,
            finish,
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
        let orbit = Orbit::new(serde_json::from_value(view["cam"].clone())?)?;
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
        let img = if let Some(device) = gpu {
            device.capture(
                &c,
                &self.t.world,
                &self.rgb[..n],
                materials,
                samples,
                rig.map(|v| &v.rig),
                None,
                true,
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
        let (body, part) = labels.get(slot - 1).ok_or("bad pick index")?;
        let z = f32::from_le_bytes(img.depth[..4].try_into()?) as f64;
        let end = if v["end"].is_null() {
            uv
        } else {
            serde_json::from_value(v["end"].clone())?
        };
        let [point, delta] = Orbit::new(serde_json::from_value(v["cam"].clone())?)?.translate(
            uv,
            end,
            z,
            v["axis"].as_str().unwrap_or("screen"),
            v["snap"].as_f64().unwrap_or(0.),
        )?;
        Ok(
            json!({"hit":true,"body":body,"part":part,"point":point,"delta":delta,"visual":slot>self.t.labels.len()}),
        )
    }
    fn goto(&mut self, to: usize, driver: &Driver, manual: Option<Vec<f64>>) -> R<()> {
        let stride = match driver {
            Driver::Learned(m) => m.stride,
            Driver::Manual(n) | Driver::Replay(_, n) => *n,
        };
        let from = if to < self.at { 0 } else { self.at };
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
        for i in from..to {
            let u = match driver {
                Driver::Replay(rows, _) => rows.get(i).ok_or("end of recording")?.clone(),
                Driver::Learned(m) => m.act(i, &row, &self.ids)?,
                Driver::Manual(_) => manual
                    .as_ref()
                    .or_else(|| self.history.get(i))
                    .ok_or("no recorded action")?
                    .clone(),
            };
            if !w.valid_target(&u) {
                return Err("invalid actuator target or range".into());
            }
            let hits = w.control_interval(&u, None, stride)?;
            let (q, v) = coordinates(&w);
            row = json!({"tick":w.state.tick,"time":w.state.tick as f64*self.t.dt,"action":u,
        "qpos":q,"qvel":v,"ncon":w.contacts.len(),"part_impulse":hits.iter().map(|x|x.impulse).collect::<Vec<_>>()});
        }
        if let Some(u) = manual {
            self.history.truncate(self.at);
            self.history.push(u)
        }
        self.at = to;
        self.t.world = w;
        self.row = row;
        Ok(())
    }
}
struct Studio {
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
            Driver::Manual(_) => ("manual", v.history.len()),
            Driver::Replay(rows, _) => ("actions", rows.len()),
            Driver::Learned(m) => ("imitation", m.phases.len()),
        };
        let mut state = json!({"rev":self.rev,"at":v.at,"length":len,"driver":driver,"row":v.row,"undo":self.undo.len(),"redo":self.redo.len(),"joints":v.t.joints});
        if full {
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
        if v["rev"] != self.rev {
            return Err("stale state, reload".into());
        }
        match op {
            "/pick" => return self.view.pick(v),
            "/seek" => {
                let to = serde_json::from_value(v["to"].clone())?;
                let manual = serde_json::from_value(v["action"].clone())?;
                self.view.goto(to, &self.driver, manual)?;
            }
            "/edit" | "/undo" | "/redo" => {
                let raw = match op {
                    "/edit" => edit::edit(&self.view.raw, &json!({"ops":v["ops"]}).to_string())?.0,
                    "/undo" => self.undo.last().ok_or("nothing to undo")?.clone(),
                    _ => self.redo.last().ok_or("nothing to redo")?.clone(),
                };
                let next = View::new(raw, &self.driver)?;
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
pub fn run(mut args: impl Iterator<Item = OsString>) -> R<()> {
    let file = args.next().ok_or(HELP)?;
    if file == "--help" {
        println!("{HELP}");
        return Ok(());
    }
    let mut port = 8121u16;
    let mut stride = None;
    let mut actions = None;
    let mut model = None;
    let mut cuda = None;
    let mut open = false;
    while let Some(k) = args.next() {
        if k == "--open" {
            open = true;
            continue;
        }
        let v = args.next().ok_or(HELP)?;
        match k.to_str().ok_or(HELP)? {
            "--cuda" if cuda.is_none() => cuda = Some(v),
            "--port" => port = v.to_str().ok_or(HELP)?.parse()?,
            "--stride" => stride = Some(v.to_str().ok_or(HELP)?.parse::<usize>()?),
            "--actions" => actions = Some(v),
            "--imitation" => model = Some(PathBuf::from(v)),
            _ => return Err(HELP.into()),
        }
    }
    if model.is_some() && (actions.is_some() || stride.is_some()) {
        return Err(HELP.into());
    }
    let n = stride.unwrap_or(10);
    if !(1..=100000).contains(&n) {
        return Err("invalid stride".into());
    }
    let driver = if let Some(p) = model {
        Driver::Learned(Model::load(&p)?)
    } else if let Some(path) = actions {
        Driver::Replay(serde_json::from_slice(&fs::read(path)?)?, n)
    } else {
        Driver::Manual(n)
    };
    let view = View::new(fs::read_to_string(file)?, &driver)?;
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
            gpu,
            view,
            driver,
            undo: vec![],
            redo: vec![],
            rev: 0,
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
        )
        .unwrap();
        Studio {
            gpu: None,
            driver,
            view,
            undo: vec![],
            redo: vec![],
            rev: 0,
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
