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
    pub sensors: crate::sensors::Bank,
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
        (3, Some(cone)) if cone == "elliptic" => Ok(w.with_elliptic(t, r)?),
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
    let mut virtuals = Vec::new();
    let mut count = 0;
    let mut seen = HashSet::new();
    for b in nodes {
        let key = text(b, "id")?;
        if !seen.insert(key) {
            return Err("duplicate body name".into());
        }
        let axes = match b["joint"]["type"].as_str() {
            Some("slide" | "hinge") => 1,
            Some("compound") => {
                let axes = b["joint"]["axes"]
                    .as_array()
                    .ok_or("missing compound axes")?;
                if !(2..=6).contains(&axes.len())
                    || axes.iter().any(|a| {
                        !matches!(a["type"].as_str(), Some("slide" | "hinge"))
                            || a.get("coupled").is_some()
                    })
                    || b["joint"].as_object().unwrap().len() != 2
                {
                    return Err("expected 2 to 6 independent compound axes".into());
                }
                axes.len()
            }
            _ => 0,
        };
        count += axes;
        if axes > 0 {
            drives.insert(key, count - 1);
        }
    }
    let mut fixed = HashMap::new();
    let mut joints = Vec::new();
    let mut ratios = Vec::new();
    let mut springs = Vec::new();
    let mut sections = Vec::new();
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
            "free" | "ball"
                if parent.is_none() && !parts.is_empty() && num(b, "gravcomp", 0.)? == 0. =>
            {
                mass = Some(properties(b, parts)?);
                free.push((key.to_owned(), bodies.len()));
            }
            "hinge" | "slide" | "compound" => {
                let props = properties(b, parts)?;
                let axes = if kind == "compound" {
                    j["axes"].as_array().unwrap().as_slice()
                } else {
                    std::slice::from_ref(j)
                };
                let first_axis = links.len();
                let parent_index = if base.is_some() {
                    None
                } else {
                    Some(earlier(parent.ok_or("missing parent")?)?)
                };
                let coupled_index = if j.get("coupled").is_some() {
                    Some(earlier(text(j, "coupled")?)?)
                } else {
                    None
                };
                for (index, j) in axes.iter().enumerate() {
                    let last = index + 1 == axes.len();
                    if j.get("dampratio").is_some() {
                        ratios.push((links.len(), required(j, "dampratio")?));
                    }
                    let stiffness = num(j, "stiffness", 0.)?;
                    if stiffness < 0. {
                        return Err("negative joint stiffness".into());
                    }
                    if stiffness > 0. {
                        springs.push((links.len(), stiffness, num(j, "springref", 0.)?));
                    }
                    let (mass, com, inertia) = if last {
                        props
                    } else {
                        virtuals.push(links.len());
                        (0., ZERO, [ZERO; 3])
                    };
                    let kind = text(j, "type")?;
                    let limit_response = if let Some(r) = j.get("limit_response") {
                        if r.as_object().map(|x| x.len()) != Some(2) {
                            return Err("invalid limit response".into());
                        }
                        Some([required(r, "time_constant")?, required(r, "damping_ratio")?])
                    } else {
                        None
                    };
                    let parent = if index == 0 {
                        parent_index
                    } else {
                        Some(first_axis + index - 1)
                    };
                    let coupled = coupled_index;
                    link = Some(links.len());
                    joints.push(if last {
                        key.to_owned()
                    } else {
                        format!("{key}:{index}")
                    });
                    links.push(Link {
                        input: if let Some(gain) = j.get("input_gain") {
                            let [lo, hi] = array(j, "control_range", [-f64::MAX, f64::MAX])?;
                            Some([gain.as_f64().ok_or("invalid input gain")?, lo, hi])
                        } else {
                            None
                        },
                        parent,
                        slide: kind == "slide",
                        offset: if index == 0 {
                            add(pos, base.unwrap_or(ZERO))
                        } else {
                            ZERO
                        },
                        axis: array(j, "axis", ZERO)?,
                        com,
                        rest: if index == 0 { quat } else { ID },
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
            }
            _ => return Err(format!("invalid joint or parent for {key}")),
        }
        if let Some(values) = b.get("fluid_sections") {
            let owner = if mass.is_some() {
                -1. - bodies.len() as f64
            } else if kind != "fixed" {
                (links.len() - 1) as f64
            } else {
                return Err("static fluid sections".into());
            };
            for value in values.as_array().ok_or("invalid fluid sections")? {
                let (m, c, t): Properties =
                    serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
                sections.push((owner, m, c, t));
            }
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
                let mask = |key: &str, default: u32| -> R<u32> {
                    match part.get(key) {
                        None => Ok(default),
                        Some(value) => value
                            .as_u64()
                            .and_then(|k| u32::try_from(k).ok())
                            .ok_or_else(|| format!("invalid {key}")),
                    }
                };
                let normal_only = match mask("condim", 3)? {
                    1 => true,
                    3 => false,
                    _ => return Err("expected condim 1 or 3".into()),
                };
                let mut mount = Mount {
                    contype: mask("contype", 1)?,
                    conaffinity: mask("conaffinity", 1)?,
                    exclusion_mask: mask("exclusion_mask", 0)?,
                    normal_only,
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
    if joints.iter().collect::<HashSet<_>>().len() != joints.len() {
        return Err("ambiguous joint names".into());
    }
    use emb_dynamics::Integrator;
    let mode = match doc.get("integrator").map(Value::as_str) {
        None | Some(Some("Euler")) => Integrator::Euler,
        Some(Some("implicit")) => Integrator::Implicit,
        Some(Some("implicitfast")) => Integrator::ImplicitFast,
        Some(Some("RK4")) => Integrator::Rk4,
        _ => return Err("expected Euler, implicit, implicitfast or RK4 integrator".into()),
    };
    let mut cables = tendons(&doc, &joints, &links)?;
    // A scalar passive spring is a one-coordinate elastic path. Keep
    // user tendon indices stable and independent of actuator saturation.
    for (axis, stiffness, rest) in springs {
        let mut c = vec![0.; links.len()];
        c[axis] = 1.;
        cables.push(emb_dynamics::Tendon {
            path: emb_dynamics::TendonPath::Fixed(c),
            stiffness,
            damping: 0.,
            rest: Some([rest; 2]),
            armature: 0.,
            drive: None,
        });
    }
    let model = Model::with_virtual_axes(
        links,
        dt,
        array(&doc, "gravity", [0., 0., -9.81])?,
        &virtuals,
    )?
    .with_integrator(mode)
    .with_tendons(cables)?
    .with_damping_ratios(&ratios)?
    .with_fluid_sections(sections)?
    .with_fluid(match doc.get("fluid") {
        None => Default::default(),
        Some(a) if a.is_object() => emb_dynamics::Fluid {
            density: num(a, "density", 0.)?,
            viscosity: num(a, "viscosity", 0.)?,
            wind: array(a, "wind", ZERO)?,
        },
        Some(_) => return Err("expected fluid object".into()),
    })?;
    let world = response(
        World::new(model, bodies)?.with_mounts(mounts)?,
        &doc["contact_response"],
    )?;
    use emb_dynamics::contact::{Compliance, Equality, Law, Pin};
    let mut pins = vec![];
    let n = joints.len();
    let endpoint = |key: &str| -> R<usize> {
        joints
            .iter()
            .position(|id| id == key)
            .or_else(|| {
                free.iter()
                    .find(|(id, _)| id == key)
                    .map(|(_, index)| n + *index)
            })
            .ok_or_else(|| format!("unknown equality endpoint {key}"))
    };
    for b in nodes {
        let j = &b["joint"];
        if j["type"] == "ball" {
            if j.as_object()
                .unwrap()
                .keys()
                .any(|s| !matches!(s.as_str(), "type" | "anchor" | "pivot"))
            {
                return Err("ball accepts local anchor and world pivot only".into());
            }
            let local_a = array(j, "anchor", ZERO)?;
            let a = endpoint(text(b, "id")?)?;
            let pivot = world.matching_anchor(a, local_a, None)?;
            pins.push(Equality {
                soft: None,
                pin: Pin {
                    a,
                    b: None,
                    local_a,
                    local_b: array(j, "pivot", pivot)?,
                },
                law: Law::Point,
            });
        }
    }
    for section in ["pins", "equalities"] {
        if let Some(items) = doc.get(section) {
            for item in items.as_array().ok_or("expected equality array")? {
                let kind = if section == "pins" {
                    "connect"
                } else {
                    text(item, "type")?
                };
                let a = endpoint(text(item, "a")?)?;
                let b = if item.get("b").is_some() {
                    Some(endpoint(text(item, "b")?)?)
                } else {
                    None
                };
                if section == "equalities"
                    && item
                        .as_object()
                        .unwrap()
                        .keys()
                        .any(|key| match key.as_str() {
                            "type" | "a" | "b" | "solref" | "solimp" => false,
                            "polycoef" => kind != "joint",
                            "torquescale" => kind != "weld",
                            "local_a" | "local_b" => kind == "joint",
                            _ => true,
                        })
                {
                    return Err("unexpected equality field".into());
                }
                let local_a = array(item, "local_a", ZERO)?;
                let local_b = if kind == "weld" && item.get("local_b").is_none() {
                    world.matching_anchor(a, local_a, b)?
                } else {
                    array(item, "local_b", ZERO)?
                };
                let pin = Pin {
                    a,
                    b,
                    local_a,
                    local_b,
                };
                let soft = if item.get("solref").is_some() || item.get("solimp").is_some() {
                    Some(Compliance::new(
                        array(item, "solref", [0.02, 1.])?,
                        array(item, "solimp", [0.9, 0.95, 0.001, 0.5, 2.])?,
                    )?)
                } else {
                    None
                };
                match kind {
                    "connect" | "weld" => {
                        pins.push(Equality {
                            soft,
                            pin,
                            law: Law::Point,
                        });
                        if kind == "weld" {
                            pins.push(Equality {
                                soft,
                                pin,
                                law: Law::Rotation(ID, num(item, "torquescale", 1.)?),
                            });
                        }
                    }
                    "joint" => pins.push(Equality {
                        soft,
                        pin,
                        law: Law::Joint(array(item, "polycoef", [0., 1., 0., 0., 0.])?),
                    }),
                    _ => return Err("unknown equality type".into()),
                }
            }
        }
    }
    if doc.get("impratio").is_some()
        && !matches!(
            doc["contact_response"]["cone"].as_str(),
            Some("pyramid" | "elliptic")
        )
    {
        return Err("impratio requires pyramid or elliptic contact response".into());
    }
    let max_friction = match doc.get("friction_mix").map(Value::as_str) {
        None => false,
        Some(Some("max")) => true,
        _ => return Err("friction_mix must be max or omitted".into()),
    };
    let euler = match doc.get("rotation_integrator").map(Value::as_str) {
        None | Some(Some("midpoint")) => false,
        Some(Some("euler")) => true,
        _ => return Err("expected rotation_integrator midpoint or euler".into()),
    };
    let world = world
        .with_euler_rotation(euler)
        .with_equalities(pins)?
        .with_max_friction(max_friction)
        .with_impedance_ratio(num(&doc, "impratio", 1.)?)?;
    Ok(Scene {
        sensors: crate::sensors::Bank::compile(&doc, &joints, &free)?,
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

fn tendons(doc: &Value, joints: &[String], links: &[Link]) -> R<Vec<emb_dynamics::Tendon>> {
    use emb_dynamics::{Attachment, Tendon, TendonPath};
    let Some(list) = doc.get("tendons") else {
        return Ok(vec![]);
    };
    let mut names = HashSet::new();
    let mut slots = HashSet::new();
    let joint = |key: &str| {
        joints
            .iter()
            .position(|j| j == key)
            .ok_or_else(|| format!("unknown tendon joint {key}"))
    };
    let mount = |key: &str| -> R<Attachment> {
        let m = &doc["sensor_frames"][key];
        if !m.is_object() {
            return Err(format!("missing tendon site {key}"));
        }
        let link = if m["owner"].is_null() {
            None
        } else {
            Some(joint(text(m, "owner")?)?)
        };
        Ok(Attachment {
            link,
            pos: array(m, "pos", ZERO)?,
        })
    };
    let mut out = vec![];
    for t in list.as_array().ok_or("invalid tendons")? {
        if !names.insert(text(t, "name")?) {
            return Err("duplicate tendon name".into());
        }
        let path = match (t.get("coefficients"), t.get("segments")) {
            (Some(terms), None) => {
                let mut c = vec![0.; joints.len()];
                let mut axes = HashSet::new();
                for term in terms.as_array().ok_or("invalid joint coefficients")? {
                    let i = joint(text(term, "joint")?)?;
                    if !axes.insert(i) {
                        return Err("duplicate joint in tendon".into());
                    }
                    c[i] = required(term, "coef")?;
                }
                TendonPath::Fixed(c)
            }
            (None, Some(parts)) => {
                let mut segments = vec![];
                for segment in parts.as_array().ok_or("invalid spatial tendon")? {
                    let guide = if segment.get("wrap").is_some() {
                        let key = text(segment, "wrap")?;
                        let frame = mount(key)?;
                        let m = &doc["sensor_frames"][key];
                        let cylinder = match text(m, "guide")? {
                            "sphere" => false,
                            "cylinder" => true,
                            _ => return Err("unsupported guide".into()),
                        };
                        let [w, x, y, z] = array(m, "quat", [1., 0., 0., 0.])?;
                        if (w * w + x * x + y * y + z * z - 1.).abs() > 1e-10 {
                            return Err("invalid guide quaternion".into());
                        }
                        let basis = [
                            [
                                1. - 2. * (y * y + z * z),
                                2. * (x * y + w * z),
                                2. * (x * z - w * y),
                            ],
                            [
                                2. * (x * y - w * z),
                                1. - 2. * (x * x + z * z),
                                2. * (y * z + w * x),
                            ],
                        ];
                        let side = if segment.get("side").is_some() {
                            Some(mount(text(segment, "side")?)?)
                        } else {
                            None
                        };
                        Some(emb_dynamics::Guide {
                            cylinder,
                            radius: required(m, "radius")?,
                            frame,
                            basis,
                            side,
                        })
                    } else {
                        if segment.get("side").is_some() {
                            return Err("side site without guide".into());
                        }
                        None
                    };
                    segments.push((
                        mount(text(segment, "a")?)?,
                        mount(text(segment, "b")?)?,
                        num(segment, "divisor", 1.)?,
                        guide,
                    ));
                }
                if segments.iter().any(|s| s.3.is_some()) {
                    TendonPath::Routed(segments)
                } else {
                    TendonPath::Spatial(
                        segments.into_iter().map(|(a, b, d, _)| (a, b, d)).collect(),
                    )
                }
            }
            _ => return Err("expected coefficients or segments".into()),
        };
        let drive = if let Some(d) = t.get("drive") {
            let i = joint(text(d, "slot")?)?;
            let l = &links[i];
            if !slots.insert(i)
                || l.coupled.is_some()
                || l.input.is_some_and(|a| a[0] != 0.)
                || l.kp != 0.
                || l.kd != 0.
            {
                return Err("tendon requires an unused control slot".into());
            }
            Some((
                i,
                [
                    required(d, "gain")?,
                    num(d, "kp", 0.)?,
                    num(d, "kd", 0.)?,
                    num(d, "limit", f64::MAX)?,
                ],
            ))
        } else {
            None
        };
        let rest = match t.get("springlength") {
            None => None,
            Some(x) if x.is_number() => Some([required(t, "springlength")?; 2]),
            Some(_) => Some(array(t, "springlength", [0.; 2])?),
        };
        out.push(Tendon {
            path,
            stiffness: num(t, "stiffness", 0.)?,
            damping: num(t, "damping", 0.)?,
            armature: num(t, "armature", 0.)?,
            rest,
            drive,
        });
    }
    Ok(out)
}
