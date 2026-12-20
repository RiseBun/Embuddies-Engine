//! Direct Engine JSON to a validated contact world, without Python or MJCF.
use emb_dynamics::{
    contact::{Body, Mount, World, MAX_COLLIDERS},
    convex::Hull,
    Link, Model,
};
use emb_geometry::{
    hull,
    mass::{compound, Properties},
    partition, recipe,
};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
type V = [f64; 3];
type R<T> = Result<T, String>;
const ID: [f64; 4] = [1., 0., 0., 0.];
const ZERO: V = [0.; 3];

pub struct Scene {
    pub world: World,
    pub dt: f64,
    pub joints: Vec<String>,
    pub labels: Vec<(String, String)>,
    pub free: Vec<(String, usize)>,
}

fn text<'a>(v: &'a Value, key: &str) -> R<&'a str> {
    v[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("expected nonempty {key}"))
}
fn num(v: &Value, key: &str, default: f64) -> R<f64> {
    match v.get(key) {
        None => Ok(default),
        Some(n) => n
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("invalid {key}")),
    }
}
fn required(v: &Value, key: &str) -> R<f64> {
    v[key]
        .as_f64()
        .ok_or_else(|| format!("missing or invalid {key}"))
}
fn array<const N: usize>(v: &Value, k: &str, default: [f64; N]) -> R<[f64; N]> {
    let Some(a) = v.get(k) else {
        return Ok(default);
    };
    let row = a
        .as_array()
        .filter(|x| x.len() == N)
        .ok_or_else(|| format!("invalid {k} dimension"))?;
    let mut out = default;
    for (x, n) in out.iter_mut().zip(row) {
        *x = n.as_f64().ok_or_else(|| format!("invalid {k}"))?
    }
    Ok(out)
}
fn add(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] + b[i])
}
pub fn properties(b: &Value, parts: &[Value]) -> R<Properties> {
    if let Some(i) = b.get("inertial") {
        let m = required(i, "mass")?;
        if m <= 0. {
            return Err("invalid explicit mass".into());
        }
        return Ok((
            m,
            serde_json::from_value(i["com"].clone()).map_err(|e| e.to_string())?,
            serde_json::from_value(i["tensor"].clone()).map_err(|e| e.to_string())?,
        ));
    }
    compound(parts)
}

fn response(w: World, v: &Value) -> R<World> {
    if v.is_null() {
        return Ok(w);
    }
    let n = v.as_object().ok_or("invalid contact response")?.len();
    if n == 2 && v.get("stiffness").is_some() {
        let k = required(v, "stiffness")?;
        let d = required(v, "damping")?;
        if k <= 0. || d < 0. {
            return Err("invalid contact response".into());
        }
        return Ok(w.with_compliance(Some([k, d]))?);
    }
    let t = required(v, "time_constant")?;
    let r = required(v, "damping_ratio")?;
    match (n, v.get("cone")) {
        (2, None) => Ok(w.with_relaxation(t, r)?),
        (3, Some(cone)) if cone == "pyramid" => Ok(w.with_pyramid(t, r)?),
        _ => Err("invalid contact response".into()),
    }
}

struct Shape {
    half: V,
    sphere: bool,
    hull: Option<std::sync::Arc<Hull>>,
    pos: V,
    rot: [f64; 4],
}
fn shapes(scene: &Value, p: &Value, id: &str) -> R<Vec<Shape>> {
    let kind = text(p, "kind")?;
    if !matches!(kind, "box" | "sphere" | "cylinder") {
        let mesh = recipe::recipe(&serde_json::to_vec(p).map_err(|e| e.to_string())?)?;
        let pieces = match scene["collision_proxies"].get(id) {
            None => partition::decompose(mesh)?,
            Some(k) if k == "convex_cells" => partition::decompose(mesh)?,
            Some(k) if k == "convex_hull" => vec![hull::hull(mesh.0)?],
            _ => return Err("unknown mesh contact model".into()),
        };
        if pieces.is_empty() {
            return Err("no collision cells".into());
        }
        return pieces
            .into_iter()
            .map(|(points, faces)| {
                let half =
                    std::array::from_fn(|i| points.iter().map(|x| x[i].abs()).fold(0., f64::max));
                Ok(Shape {
                    half,
                    sphere: false,
                    hull: Some(Hull::new(points, faces)?.shared()),
                    pos: ZERO,
                    rot: ID,
                })
            })
            .collect();
    }
    let scale = num(p, "scale", 1.)?;
    if scale <= 0. {
        return Err("invalid scale".into());
    }
    let half = match kind {
        "box" => array(p, "size", ZERO)?.map(|x| 0.5 * x),
        "sphere" => [required(p, "radius")?; 3],
        _ => {
            let r = required(p, "radius")?;
            [r, r, 0.5 * required(p, "height")?]
        }
    }
    .map(|x| x * scale);
    let hull = if kind == "cylinder" && scene["cylinder_proxy"] != "box" {
        Some(Hull::cylinder(half[0], half[2])?.shared())
    } else {
        None
    };
    Ok(vec![Shape {
        half,
        hull,
        sphere: kind == "sphere",
        pos: array(p, "pos", ZERO)?,
        rot: array(p, "quat", ID)?,
    }])
}

pub fn compile(raw: &[u8]) -> R<Scene> {
    let doc: Value = serde_json::from_slice(raw).map_err(|e| e.to_string())?;
    let dt = num(&doc, "dt", 0.002)?;
    let nodes = doc["bodies"].as_array().ok_or("expected bodies")?;
    let mut drives = HashMap::new();
    let mut seen = HashSet::new();
    for b in nodes {
        let key = text(b, "id")?;
        if !seen.insert(key) {
            return Err("duplicate body name".into());
        }
        if matches!(b["joint"]["type"].as_str(), Some("slide" | "hinge")) {
            drives.insert(key, drives.len());
        }
    }
    let mut fixed = HashMap::new();
    let mut joints = Vec::new();
    let mut free = Vec::new();
    let mut links = Vec::new();
    let mut bodies = Vec::new();
    let mut mounts = Vec::new();
    let mut labels = Vec::new();
    for b in nodes {
        let key = text(b, "id")?;
        let parts = b["parts"].as_array().ok_or("expected parts")?;
        let j = &b["joint"];
        if !j.is_null() && !j.is_object() {
            return Err("invalid joint".into());
        }
        let kind = if j.get("type").is_some() {
            text(j, "type")?
        } else {
            "fixed"
        };
        let pos = array(b, "pos", ZERO)?;
        let quat = array(b, "quat", ID)?;
        let parent = if b["parent"].is_null() {
            None
        } else {
            Some(text(b, "parent")?)
        };
        let base = match parent {
            None => Some(ZERO),
            Some(k) => fixed.get(k).copied(),
        };
        let drive = |id: &str| {
            drives
                .get(id)
                .copied()
                .ok_or_else(|| format!("unknown drive {id}"))
        };
        let earlier = |id: &str| {
            drive(id).and_then(|i| {
                if i < links.len() {
                    Ok(i)
                } else {
                    Err("expected ordered drives".into())
                }
            })
        };
        let mut link = None;
        let mut mass = None;
        let mut origin = ZERO;
        match kind {
            "fixed" if quat == ID => {
                origin = add(pos, base.ok_or("unsupported fixed parent")?);
                fixed.insert(key, origin);
            }
            "free" if parent.is_none() && !parts.is_empty() && num(b, "gravcomp", 0.)? == 0. => {
                mass = Some(properties(b, parts)?);
                free.push((key.to_owned(), bodies.len()));
            }
            "hinge" | "slide" => {
                let (mass, com, inertia) = properties(b, parts)?;
                let limit_response = if let Some(r) = j.get("limit_response") {
                    if r.as_object().map(|x| x.len()) != Some(2) {
                        return Err("invalid limit response".into());
                    }
                    Some([required(r, "time_constant")?, required(r, "damping_ratio")?])
                } else {
                    None
                };
                let parent = if base.is_some() {
                    None
                } else {
                    Some(earlier(parent.ok_or("missing parent")?)?)
                };
                let coupled = if j.get("coupled").is_some() {
                    Some(earlier(text(j, "coupled")?)?)
                } else {
                    None
                };
                link = Some(links.len());
                joints.push(key.to_owned());
                links.push(Link {
                    parent,
                    slide: kind == "slide",
                    offset: add(pos, base.unwrap_or(ZERO)),
                    axis: array(j, "axis", ZERO)?,
                    com,
                    rest: quat,
                    inertia,
                    mass,
                    armature: num(j, "armature", 0.)?,
                    damping: num(j, "damping", 2.)?,
                    kp: required(j, "kp")?,
                    gravcomp: num(b, "gravcomp", 0.)?,
                    home: num(j, "home", 0.)?,
                    kd: num(j, "kd", 0.)?,
                    effort: num(j, "effort", f64::MAX)?,
                    coupled,
                    limits: array(j, "range", [1., -1.])?,
                    limit_response,
                });
            }
            _ => return Err(format!("invalid joint or parent for {key}")),
        }
        let exclude_link = if b.get("exclude_link").is_some() {
            Some(drive(text(b, "exclude_link")?)?)
        } else {
            None
        };
        let first = bodies.len();
        let mut ids = HashSet::new();
        for part in parts {
            let id = text(part, "id")?;
            if !ids.insert(id) {
                return Err("duplicate collider name".into());
            }
            for shape in shapes(&doc, part, id).map_err(|e| format!("{key}/{id}: {e}"))? {
                if bodies.len() >= MAX_COLLIDERS {
                    return Err("too many colliders".into());
                }
                let mut body = Body {
                    link,
                    sphere: shape.sphere,
                    half: shape.half,
                    hull: shape.hull,
                    mass: 0.,
                    friction: num(part, "friction", 0.7)?,
                    p: add(origin, shape.pos),
                    quat: shape.rot,
                    v: array(b, "velocity", ZERO)?,
                    w: array(b, "omega", ZERO)?,
                    inertial: None,
                };
                let mut mount = Mount {
                    owner: bodies.len(),
                    part: labels.len(),
                    offset: ZERO,
                    quat: ID,
                    exclude_link,
                };
                if let Some((m, c, t)) = mass {
                    mount.owner = first;
                    mount.offset = shape.pos;
                    mount.quat = shape.rot;
                    if bodies.len() == first {
                        body.mass = m;
                        body.p = pos;
                        body.quat = quat;
                        body.inertial = Some((c, t));
                    } else {
                        body.p = ZERO;
                        body.quat = ID;
                        body.v = ZERO;
                        body.w = ZERO;
                    }
                }
                bodies.push(body);
                mounts.push(mount);
            }
            labels.push((key.to_owned(), id.to_owned()));
        }
    }
    let model = Model::new(links, dt, [0., 0., -9.81])?;
    let world = response(
        World::new(model, bodies)?.with_mounts(mounts)?,
        &doc["contact_response"],
    )?;
    Ok(Scene {
        world,
        dt,
        joints,
        labels,
        free,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn nested_frames_and_shared_owner() {
        let mut s = json!({"bodies":[
 {"id":"base","pos":[1,0,0],"parts":[]},
 {"id":"drive","parent":"base","joint":{"type":"slide","range":[0,1],"axis":[1,0,0],"kp":80},"parts":[{"id":"p","kind":"box","size":[0.1,0.1,0.1]}]},
 {"id":"pair","joint":{"type":"free"},"pos":[0,0,2],"parts":[{"id":"p","kind":"sphere","radius":0.1},{"id":"q","kind":"sphere","pos":[0.3,0,0],"radius":0.1}]}]});
        let mut t = compile(&serde_json::to_vec(&s).unwrap()).unwrap();
        assert_eq!(t.world.link_frames()[0].0, [1., 0., 0.]);
        assert_eq!(t.free, vec![("pair".to_string(), 1)]);
        assert_eq!(t.labels.len(), 3);
        assert!(t.world.bodies()[1].mass > 0.);
        assert_eq!(t.world.bodies()[2].mass, 0.);
        t.world.advance(&[0.2], 10).unwrap();
        assert!(t.world.state.q[0] > 0.);
        assert!(t.world.bodies()[1].p[2] < 2.);
        s["bodies"][2]["parts"][1]["id"] = json!("p");
        assert!(compile(&serde_json::to_vec(&s).unwrap()).is_err());
    }
    #[test]
    fn reject_invalid_inputs() {
        for s in [
            r#"{"bodies":[{"id":"a","parent":"unknown","parts":[]}]}"#,
            r#"{"bodies":[{"id":"a","joint":{"type":"free"},"parts":[]}]}"#,
            r#"{"bodies":[{"id":"a","parts":[{"id":"b","kind":"box","size":[1,2]}]}]}"#,
            r#"{"bodies":[],"contact_response":{"time_constant":0.0001,"damping_ratio":1}}"#,
        ] {
            assert!(compile(s.as_bytes()).is_err());
        }
    }
}
