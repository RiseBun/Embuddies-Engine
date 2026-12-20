//! File-in, JSON Lines-out CPU simulation. No embedded language runtime.
use emb_world::{native::coordinates, scene, visual};
use serde_json::json;
use std::{
    ffi::OsString,
    fs,
    io::{self, Write},
};
const HELP:&str="emb simulate SCENE.json ACTIONS.json [--stride N] [--frames NEW_DIR [--visual] [--studio] [--cuda N]]\nActions are an array of position vectors. Emits one initial state and one JSON line per command.";
pub fn run(mut args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn std::error::Error>> {
    let scene = args.next().ok_or(HELP)?;
    if scene == "--help" || scene == "-h" {
        println!("{HELP}");
        return Ok(());
    }
    let input = args.next().ok_or(HELP)?;
    let mut stride = None;
    let mut dir = None;
    let mut ordinal = None;
    let (mut show, mut studio) = (false, false);
    while let Some(opt) = args.next() {
        if opt == "--visual" && !show {
            show = true;
            continue;
        }
        if opt == "--studio" && !studio {
            studio = true;
            continue;
        }
        let arg = args.next().ok_or(HELP)?;
        if opt == "--cuda" && ordinal.is_none() {
            ordinal = Some(arg.to_str().ok_or(HELP)?.parse::<i32>()?);
        } else if opt == "--stride" && stride.is_none() {
            stride = Some(arg.to_str().ok_or(HELP)?.parse::<usize>()?);
        } else if opt == "--frames" && dir.is_none() {
            dir = Some(PathBuf::from(arg));
        } else {
            return Err(HELP.into());
        }
    }
    if (show || studio || ordinal.is_some()) && dir.is_none() {
        return Err(HELP.into());
    }
    let stride = stride.unwrap_or(1);
    if !(1..=100000).contains(&stride) {
        return Err(HELP.into());
    }
    let raw = emb_world::mjcf::read_scene(scene)?.into_bytes();
    let mut t = scene::compile(&raw)?;
    let actions: Vec<Vec<f64>> = serde_json::from_slice(&fs::read(input)?)?;
    if actions.iter().any(|a| a.len() != t.joints.len()) {
        return Err("action dimension mismatch".into());
    }
    let gpu = ordinal
        .map(emb_cuda::CudaCamera::new)
        .transpose()?
        .map(std::sync::Arc::new);
    let mut sensors = dir
        .map(|d| Sensors::new(d, &raw, &t, show, studio, gpu))
        .transpose()?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    let (q, v) = coordinates(&t.world);
    let row = json!({"schema":"emb.simulate.v1","tick":0,"time":0.,"dt":t.dt,"stride":stride,"joints":t.joints,"free_bodies":t.free.iter().map(|x|&x.0).collect::<Vec<_>>(),"parts":t.labels,"qpos":q,"qvel":v,"sensors":t.sensors.sample(&t.world,t.dt),"initial_penetration":t.world.initial_penetration()});
    if let Some(s) = &mut sensors {
        s.write(&t.world, &row)?;
    }
    writeln!(out, "{row}")?;
    for u in actions {
        let hits = t.world.control_interval(&u, None, stride)?;
        let (q, v) = coordinates(&t.world);
        let tick = t.world.state.tick;
        let row = json!({"action":u,"pin_error_m":t.world.pin_errors(),"equality_residuals":t.world.equality_residuals(),"tick":tick,"time":t.dt*tick as f64,"qpos":q,"qvel":v,"ncon":t.world.contacts.len(),
  "sensors":t.sensors.sample(&t.world,t.dt),"part_force_N":hits.iter().map(|p|p.impulse.map(|x|x/(stride as f64*t.dt))).collect::<Vec<_>>(),
  "normal_load_N":hits.iter().map(|p|p.normal_impulse/(stride as f64*t.dt)).collect::<Vec<_>>(),
  "part_impulse":hits.iter().map(|p|p.impulse).collect::<Vec<_>>(),
  "part_steps":hits.iter().map(|p|p.active_steps).collect::<Vec<_>>(),
  "part_first":hits.iter().map(|p|p.first.map_or(-1,i64::from)).collect::<Vec<_>>() });
        if let Some(s) = &mut sensors {
            s.write(&t.world, &row)?;
        }
        writeln!(out, "{row}")?;
    }
    out.flush()?;
    if let Some(s) = sensors {
        s.finish()?;
    }
    Ok(())
}
use emb_dynamics::camera::Camera;
use std::path::PathBuf;
type ResultT<T> = Result<T, Box<dyn std::error::Error>>;
type V = [f64; 3];
pub(crate) struct Sensors {
    sequence: Option<emb_cuda::sequence::Sequence>,
    pub(crate) workers: usize,
    camera: Camera,
    colors: Vec<V>,
    visuals: Option<visual::Visuals>,
    finishes: Option<Vec<[f64; 2]>>,
    dir: PathBuf,
    streams: [io::BufWriter<fs::File>; 5],
    frames: usize,
}
fn unit(v: V) -> ResultT<V> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !norm.is_finite() || norm < 1e-10 {
        return Err("degenerate camera axes".into());
    }
    Ok(v.map(|x| x / norm))
}
impl Sensors {
    pub(crate) fn new(
        dir: PathBuf,
        raw: &[u8],
        t: &scene::Scene,
        show: bool,
        studio: bool,
        gpu: Option<std::sync::Arc<emb_cuda::CudaCamera>>,
    ) -> ResultT<Self> {
        let doc: serde_json::Value = serde_json::from_slice(raw)?;
        let origin: V = match doc.get("camera") {
            Some(x) => serde_json::from_value(x.clone())?,
            None => [0., -1., 0.9],
        };
        let a: [f64; 6] = match doc.get("axes") {
            Some(x) => serde_json::from_value(x.clone())?,
            None => [1., 0., 0., 0., 0.6, 0.8],
        };
        let r = unit([a[0], a[1], a[2]])?;
        let projection: f64 = (0..3).map(|i| r[i] * a[i + 3]).sum();
        let d = unit(std::array::from_fn(|i| projection * r[i] - a[i + 3]))?;
        let z = std::array::from_fn(|i| {
            r[(i + 1) % 3] * d[(i + 2) % 3] - r[(i + 2) % 3] * d[(i + 1) % 3]
        });
        let f = 60. / (std::f64::consts::PI / 8.).tan();
        let camera = Camera {
            width: 160,
            height: 120,
            origin,
            axes: [r, d, z],
            intrinsics: [f, f, 79.5, 59.5],
        };
        let Palette {
            colors,
            finishes,
            visuals,
        } = palette(&doc, &t, show, studio)?;
        if show && visuals.is_none() {
            return Err("no visual surfaces".into());
        }
        fs::create_dir(&dir)?;
        let open = |name: &str| fs::File::create_new(dir.join(name)).map(io::BufWriter::new);
        let streams = [
            open("rgb.u8")?,
            open("depth.f32")?,
            open("part.u16")?,
            open("normal.f32")?,
            open("states.jsonl")?,
        ];
        Ok(Self {
            workers: 4,
            sequence: gpu.map(|g| {
                emb_cuda::sequence::Sequence::new(g, visuals.as_ref().map(|v| v.rig.clone()))
            }),
            camera,
            dir,
            colors,
            visuals,
            finishes: studio.then_some(finishes),
            streams,
            frames: 0,
        })
    }
    pub(crate) fn write(
        &mut self,
        world: &emb_world::native::World,
        row: &serde_json::Value,
    ) -> ResultT<()> {
        let img = if let Some(batch) = &mut self.sequence {
            batch.push(
                &self.camera,
                world,
                &self.colors,
                self.finishes.as_deref(),
                if self.finishes.is_some() { 4 } else { 1 },
            )?
        } else {
            Some(self.camera.capture(
                world,
                &self.colors,
                self.finishes.as_deref(),
                self.workers,
                if self.finishes.is_some() { 4 } else { 1 },
                self.visuals.as_ref().map(|v| v.rig.as_ref()),
            )?)
        };
        if let Some(img) = img {
            self.planes(img)?;
        }
        writeln!(self.streams[4], "{row}")?;
        self.frames += 1;
        Ok(())
    }
    fn planes(&mut self, img: emb_dynamics::camera::Image) -> ResultT<()> {
        for (out, data) in self
            .streams
            .iter_mut()
            .zip([img.rgb, img.depth, img.ids, img.normals])
        {
            out.write_all(&data)?
        }
        Ok(())
    }
    pub(crate) fn finish(mut self) -> ResultT<()> {
        if let Some(batch) = &mut self.sequence {
            if let Some(img) = batch.flush()? {
                self.planes(img)?;
            }
        }
        for file in &mut self.streams {
            file.flush()?;
        }
        let c = self.camera;
        let mut meta = json!({"schema":"emb.sensor.v1","frames":self.frames,"width":c.width,"height":c.height,"origin":c.origin,"axes":c.axes,"intrinsics":c.intrinsics,"layout":"frame, row, column, channel; top left; little endian","rgb.u8":"RGB","depth.f32":"optical metres, background 0","part.u16":"1-based index in states.jsonl parts, background 0","normal.f32":"world XYZ","states.jsonl":"initial frame then one per action"});
        if let Some(batch) = self.sequence {
            meta["camera_device"] = json!(batch.device()?);
            meta["camera_batches"] = json!(batch.dispatches());
        }
        if let Some(v) = self.visuals {
            meta["camera_labels"] = json!(v.labels);
            meta["part.u16"] = json!("1-based index in camera_labels, background 0");
        }
        if self.finishes.is_some() {
            meta["shading"] = json!("studio");
        }
        let tmp = self.dir.join("camera.tmp");
        fs::write(&tmp, serde_json::to_vec_pretty(&meta)?)?;
        fs::rename(tmp, self.dir.join("camera.json"))?;
        Ok(())
    }
}

pub(crate) struct Palette {
    pub colors: Vec<V>,
    pub finishes: Vec<[f64; 2]>,
    pub visuals: Option<visual::Visuals>,
}
pub(crate) fn palette(
    doc: &serde_json::Value,
    t: &scene::Scene,
    show: bool,
    studio: bool,
) -> ResultT<Palette> {
    let mut colors = vec![];
    let mut finishes = vec![];
    for b in doc["bodies"].as_array().ok_or("expected bodies")? {
        for part in b["parts"].as_array().ok_or("expected parts")? {
            let color = match part.get("rgba") {
                None => [0.35, 0.55, 0.8],
                Some(x) => [
                    x[0].as_f64().ok_or("invalid red")?,
                    x[1].as_f64().ok_or("invalid green")?,
                    x[2].as_f64().ok_or("invalid blue")?,
                ],
            };
            colors.push(color);
            if studio {
                finishes.push(visual::finish(part)?)
            }
        }
    }
    let visuals = if show {
        visual::compile(doc, &t.joints, &t.labels)?
    } else {
        None
    };
    if let Some(v) = &visuals {
        colors.extend_from_slice(&v.colors);
        finishes.extend_from_slice(&v.materials);
    }
    Ok(Palette {
        colors,
        finishes,
        visuals,
    })
}
