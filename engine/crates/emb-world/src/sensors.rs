//! Compiled sensor requests. Evaluate directly at the reported state,
// including after playback, rewind or a GPU state transfer.
use emb_dynamics::contact::{Motion, World};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
type R<T> = Result<T, String>;
type V = [f64; 3];
const ID: [f64; 4] = [1., 0., 0., 0.];
#[derive(Clone, Copy)]
struct Mount {
    owner: Option<usize>,
    p: V,
    q: [f64; 4],
}
impl Mount {
    const ROOT: Self = Self {
        owner: None,
        p: [0.; 3],
        q: ID,
    };
    fn sample(self, frames: &[Motion]) -> Motion {
        self.owner
            .map_or(Motion::WORLD, |k| frames[k])
            .offset(self.p, self.q)
    }
}
#[derive(Clone, Copy)]
enum Kind {
    Clock,
    Tendon(usize, bool),
    Pos(usize),
    Vel(usize),
    FramePos,
    Quat,
    Axis(usize),
    Linear,
    Angular,
    Gyro,
    LocalVelocity,
    Magnetic,
    Range,
}
struct Sensor {
    key: String,
    kind: Kind,
    source: Mount,
    reference: Mount,
    cutoff: f64,
}
pub struct Bank {
    channels: Vec<Sensor>,
    magnetic: V,
}
fn vector<const N: usize>(doc: &Value, k: &str, default: [f64; N]) -> R<[f64; N]> {
    let Some(row) = doc.get(k) else {
        return Ok(default);
    };
    let a = row
        .as_array()
        .filter(|v| v.len() == N)
        .ok_or_else(|| format!("expected {N} entries for {k}"))?;
    let mut out = default;
    for (x, v) in out.iter_mut().zip(a) {
        *x = v
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or("invalid sensor number")?;
    }
    Ok(out)
}
fn text<'a>(d: &'a Value, k: &str) -> R<&'a str> {
    d[k].as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("missing sensor {k}"))
}
impl Bank {
    pub(crate) fn compile(doc: &Value, joints: &[String], free: &[(String, usize)]) -> R<Self> {
        let mut channels = vec![];
        let mut mounts = HashMap::new();
        let mut names = HashSet::new();
        let magnetic = vector(doc, "magnetic", [0., -0.5, 0.])?;
        if let Some(frames) = doc.get("sensor_frames") {
            let frames = frames
                .as_object()
                .filter(|f| f.len() <= 4096)
                .ok_or("invalid sensor frames")?;
            for (name, f) in frames {
                if !f.is_object() {
                    return Err("invalid sensor mount".into());
                }
                let owner = if f["owner"].is_null() {
                    None
                } else {
                    let key = text(f, "owner")?;
                    Some(
                        joints
                            .iter()
                            .position(|id| id == key)
                            .or_else(|| {
                                free.iter()
                                    .find(|(id, _)| id == key)
                                    .map(|(_, i)| joints.len() + *i)
                            })
                            .ok_or_else(|| format!("invalid sensor frame owner {key}"))?,
                    )
                };
                let q = vector(f, "quat", ID)?;
                let length = q.iter().map(|x| x * x).sum::<f64>().sqrt();
                if !(length > 1e-12 && length.is_finite()) {
                    return Err("invalid sensor frame quaternion".into());
                }
                mounts.insert(
                    name.as_str(),
                    Mount {
                        owner,
                        p: vector(f, "pos", [0.; 3])?,
                        q: q.map(|x| x / length),
                    },
                );
            }
        }
        if let Some(specs) = doc.get("sensors") {
            for s in specs
                .as_array()
                .filter(|a| a.len() <= 1024)
                .ok_or("invalid sensors")?
            {
                let key = text(s, "name")?.to_owned();
                if !names.insert(key.clone()) {
                    return Err(format!("duplicate sensor {key}"));
                }
                let cutoff = match s.get("cutoff") {
                    None => 0.,
                    Some(v) => v
                        .as_f64()
                        .filter(|x| x.is_finite() && *x >= 0.)
                        .ok_or("invalid sensor cutoff")?,
                };
                let joint = || {
                    let k = text(s, "joint")?;
                    joints
                        .iter()
                        .position(|id| id == k)
                        .ok_or_else(|| format!("unknown sensor joint {k}"))
                };
                let at = |k| {
                    let id = text(s, k)?;
                    mounts
                        .get(id)
                        .copied()
                        .ok_or_else(|| format!("unknown sensor frame {id}"))
                };
                let kind = match text(s, "type")? {
                    "clock" => Kind::Clock,
                    kind @ ("tendonpos" | "tendonvel") => {
                        let name = text(s, "tendon")?;
                        let i = doc["tendons"]
                            .as_array()
                            .and_then(|xs| xs.iter().position(|t| t["name"] == name))
                            .ok_or("unknown sensor tendon")?;
                        Kind::Tendon(i, kind == "tendonvel")
                    }
                    "jointpos" => Kind::Pos(joint()?),
                    "jointvel" => Kind::Vel(joint()?),
                    "framepos" => Kind::FramePos,
                    "framequat" => Kind::Quat,
                    "framexaxis" => Kind::Axis(0),
                    "frameyaxis" => Kind::Axis(1),
                    "framezaxis" => Kind::Axis(2),
                    "framelinvel" => Kind::Linear,
                    "frameangvel" => Kind::Angular,
                    "gyro" => Kind::Gyro,
                    "velocimeter" => Kind::LocalVelocity,
                    "magnetometer" => Kind::Magnetic,
                    "rangefinder" => Kind::Range,
                    k => return Err(format!("unsupported sensor {k}")),
                };
                let source = match kind {
                    Kind::Clock | Kind::Tendon(..) | Kind::Pos(_) | Kind::Vel(_) => Mount::ROOT,
                    _ => at("frame")?,
                };
                let reference = if s.get("reference").is_some() {
                    at("reference")?
                } else {
                    Mount::ROOT
                };
                channels.push(Sensor {
                    key,
                    kind,
                    source,
                    reference,
                    cutoff,
                });
            }
        }
        Ok(Self { channels, magnetic })
    }
    pub fn sample(&self, w: &World, dt: f64) -> Value {
        if self.channels.is_empty() {
            return json!({});
        }
        let frames = w.motion_frames();
        let mut cables = None;
        let mut values = serde_json::Map::new();
        for channel in &self.channels {
            if [channel.source.owner, channel.reference.owner]
                .into_iter()
                .flatten()
                .any(|k| k >= frames.len())
                || matches!(channel.kind,Kind::Pos(i)|Kind::Vel(i) if i>=w.state.q.len() || i>=w.state.v.len())
            {
                values.insert(channel.key.clone(), Value::Null);
                continue;
            }
            let f = channel.source.sample(&frames);
            let r = f.relative_to(&channel.reference.sample(&frames));
            let mut v = match channel.kind {
                Kind::Tendon(i, velocity) => {
                    let Some(&(l, v)) = cables.get_or_insert_with(|| w.tendon_state()).get(i)
                    else {
                        values.insert(channel.key.clone(), Value::Null);
                        continue;
                    };
                    vec![if velocity { v } else { l }]
                }
                Kind::Clock => vec![w.state.tick as f64 * dt],
                Kind::Pos(i) => vec![w.state.q[i]],
                Kind::Vel(i) => vec![w.state.v[i]],
                Kind::FramePos => r.position.to_vec(),
                Kind::Quat => r.orientation.to_vec(),
                Kind::Linear => r.velocity.to_vec(),
                Kind::Angular => r.omega.to_vec(),
                Kind::Axis(i) => r.axis(i).to_vec(),
                Kind::Gyro => f.local(f.omega).to_vec(),
                Kind::LocalVelocity => f.local(f.velocity).to_vec(),
                Kind::Magnetic => f.local(self.magnetic).to_vec(),
                Kind::Range => vec![w.range_sample(f.position, f.axis(2), channel.source.owner)],
            };
            let c = channel.cutoff;
            if c > 0. && !matches!(channel.kind, Kind::Axis(_) | Kind::Quat) {
                for x in &mut v {
                    *x = if matches!(channel.kind, Kind::Range) {
                        x.min(c)
                    } else {
                        x.clamp(-c, c)
                    };
                }
            }
            values.insert(channel.key.clone(), json!(v));
        }
        Value::Object(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn instrumented_import() {
        let xml = include_str!("../../../../examples/instrumented.xml");
        let raw = crate::mjcf::from_upload(xml, &HashMap::new()).unwrap();
        let scene = crate::scene::compile(raw.as_bytes()).unwrap();
        let values = scene.sensors.sample(&scene.world, scene.dt);
        assert_eq!(values.as_object().unwrap().len(), 18);
        assert_eq!(values["gyro"], json!([0., 0., 0.]));
        assert!((values["distance"][0].as_f64().unwrap() - 0.26).abs() < 1e-10);
        let doc: Value = serde_json::from_str(&raw).unwrap();
        assert!(doc["sensor_frames"].get("geom:floor").is_none());
    }
    #[test]
    fn malformed_channels() {
        for v in [
            json!({"sensor_frames":{"x":3}}),
            json!({"sensors":[{"type":"gyro","name":"g","frame":"missing"}]}),
            json!({"sensor_frames":{"x":{"quat":[0,0,0,0]}}}),
            json!({"sensors":[{"type":"clock","name":"t","cutoff":-1}]}),
        ] {
            assert!(Bank::compile(&v, &[], &[]).is_err());
        }
    }
}
