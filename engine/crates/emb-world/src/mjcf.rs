//! Native MJCF front end. Resolve includes before defaults, then flatten
//! body frames into the engine's joint-pivot coordinate convention.
use emb_geometry::{asset, mass};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap as Map, BTreeSet as Set, HashMap},
    fs,
    path::Path,
};
type R<T> = Result<T, String>;
type Attr = Map<String, String>;
type V = [f64; 3];
type Q = [f64; 4];
const Z: V = [0.; 3];
const ID: Q = [1., 0., 0., 0.];
#[derive(Default, Clone)]
struct Node {
    tag: String,
    a: Attr,
    kids: Vec<Node>,
}
fn get<'a>(a: &'a Attr, k: &str, d: &'a str) -> &'a str {
    a.get(k).map_or(d, String::as_str)
}
fn req<'a>(a: &'a Attr, k: &str) -> R<&'a str> {
    a.get(k)
        .filter(|s| !s.is_empty())
        .map(String::as_str)
        .ok_or_else(|| format!("missing {k}"))
}
fn numbers(s: &str) -> R<Vec<f64>> {
    s.split_whitespace()
        .map(|x| {
            x.parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("invalid MJCF number {x}"))
        })
        .collect()
}
fn arr<const N: usize>(a: &Attr, k: &str, d: [f64; N]) -> R<[f64; N]> {
    match a.get(k) {
        Some(s) => numbers(s)?
            .try_into()
            .map_err(|_| format!("{k} needs {N} values")),
        None => Ok(d),
    }
}
fn num(a: &Attr, k: &str, d: f64) -> R<f64> {
    Ok(arr(a, k, [d])?[0])
}
fn attrs(a: &Attr, keys: &str) -> R<()> {
    for k in a.keys() {
        if !keys.split_whitespace().any(|x| x == k) {
            return Err(format!("unsupported MJCF attribute {k}"));
        }
    }
    Ok(())
}
fn add(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn norm<const N: usize>(a: [f64; N]) -> f64 {
    a.iter().map(|v| v * v).sum::<f64>().sqrt()
}
fn unit<const N: usize>(a: [f64; N]) -> R<[f64; N]> {
    let l = norm(a);
    if !(l > 1e-14 && l.is_finite()) {
        return Err("invalid direction".into());
    }
    Ok(a.map(|x| x / l))
}
fn mul([a, b, c, d]: Q, [w, x, y, z]: Q) -> Q {
    [
        a * w - b * x - c * y - d * z,
        a * x + b * w + c * z - d * y,
        a * y + c * w + d * x - b * z,
        a * z + d * w + b * y - c * x,
    ]
}
fn rot(q: Q, [x, y, z]: V) -> V {
    let [w, i, j, k] = q;
    let [_, a, b, c] = mul(mul(q, [0., x, y, z]), [w, -i, -j, -k]);
    [a, b, c]
}
fn align(v: V) -> R<Q> {
    let [x, y, z] = unit(v)?;
    if z < -1. + 1e-14 {
        return Ok([0., 1., 0., 0.]);
    }
    unit([1. + z, -y, x, 0.])
}
#[derive(Clone, Copy)]
struct Frame(V, Q);
impl Frame {
    fn point(self, x: V) -> V {
        add(self.0, rot(self.1, x))
    }
    fn compose(self, f: Self) -> Self {
        Frame(self.point(f.0), mul(self.1, f.1))
    }
}
fn frame(a: &Attr, angle: f64) -> R<Frame> {
    if ["quat", "axisangle", "euler", "zaxis"]
        .iter()
        .filter(|k| a.contains_key(**k))
        .count()
        > 1
    {
        return Err("conflicting orientations".into());
    }
    let q = if a.contains_key("axisangle") {
        let [x, y, z, t] = arr(a, "axisangle", ID)?;
        let (s, c) = (t * angle * 0.5).sin_cos();
        let [i, j, k] = unit([x, y, z])?.map(|v| v * s);
        [c, i, j, k]
    } else if a.contains_key("euler") {
        let mut q = ID;
        for (i, v) in arr(a, "euler", Z)?.into_iter().enumerate() {
            let r = if angle == 1. {
                v
            } else {
                v / 180. * std::f64::consts::PI
            };
            let (s, c) = (r * 0.5).sin_cos();
            let mut p = [c, 0., 0., 0.];
            p[i + 1] = s;
            q = mul(q, p)
        }
        q
    } else if a.contains_key("zaxis") {
        align(arr(a, "zaxis", Z)?)?
    } else {
        let q = arr(a, "quat", ID)?;
        if (norm(q) - 1.).abs() <= 1e-14 {
            q
        } else {
            unit(q)?
        }
    };
    Ok(Frame(arr(a, "pos", Z)?, q))
}
struct Files<'a> {
    read: &'a dyn Fn(&str) -> R<Vec<u8>>,
    seen: Set<String>,
    budget: usize,
    nodes: usize,
}
impl Files<'_> {
    fn bytes(&mut self, name: &str) -> R<Vec<u8>> {
        if name.contains([':', '\\'])
            || Path::new(name).components().any(|c| {
                !matches!(
                    c,
                    std::path::Component::Normal(_) | std::path::Component::CurDir
                )
            })
        {
            return Err("expected relative MJCF asset path".into());
        }
        let bytes = (self.read)(name)?;
        self.budget = self
            .budget
            .checked_sub(bytes.len())
            .ok_or("MJCF asset budget exceeded")?;
        Ok(bytes)
    }
    fn parse(&mut self, xml: &str, depth: usize) -> R<Node> {
        if xml.len() > 4 * 1024 * 1024 {
            return Err("MJCF file exceeds 4 MiB".into());
        }
        let doc = roxmltree::Document::parse_with_options(
            xml,
            roxmltree::ParsingOptions {
                nodes_limit: 50000,
                ..Default::default()
            },
        )
        .map_err(|e| e.to_string())?;
        self.node(doc.root_element(), depth)
    }
    fn node(&mut self, n: roxmltree::Node, depth: usize) -> R<Node> {
        self.nodes += 1;
        if depth > 64 || self.nodes > 50000 {
            return Err("MJCF expansion limit".into());
        }
        let mut item = Node {
            tag: n.tag_name().name().into(),
            a: n.attributes()
                .map(|x| (x.name().into(), x.value().into()))
                .collect(),
            kids: vec![],
        };
        for c in n.children().filter(|c| c.is_element()) {
            if c.has_tag_name("include") {
                let file = c.attribute("file").ok_or("missing include file")?;
                if !self.seen.insert(file.to_string()) || self.seen.len() > 128 {
                    return Err(format!("duplicate or recursive include {file}"));
                }
                let bytes = self.bytes(file)?;
                let child = self.parse(
                    std::str::from_utf8(&bytes).map_err(|_| "invalid include UTF-8")?,
                    depth + 1,
                )?;
                item.kids.extend(child.kids)
            } else {
                item.kids.push(self.node(c, depth + 1)?)
            }
        }
        Ok(item)
    }
}
type Class = Map<String, Attr>;
#[derive(Default)]
struct Compiler {
    fluid_enabled: bool,
    angle: f64,
    classes: Map<String, Class>,
    materials: Map<String, [f64; 4]>,
    meshes: Map<String, Value>,
    bodies: Vec<Value>,
    names: Set<String>,
    joints: Map<String, String>,
    servos: Map<String, Attr>,
    pending: Vec<Attr>,
    tendon_drives: Map<String, Value>,
    warnings: Set<String>,
    goal: Vec<f64>,
    locked: Set<usize>,
    serial: usize,
    mesh_bytes: usize,
    frames: Map<String, Frame>,
    sensor_frames: Map<String, Value>,
    excluded: Map<String, u32>,
    no_contacts: bool,
}
fn overlay(a: &mut Attr, b: &Attr) {
    for keys in [
        &["quat", "axisangle", "euler", "zaxis"][..],
        &["fromto", "pos"][..],
    ] {
        if keys.iter().any(|k| b.contains_key(*k)) {
            for k in keys {
                a.remove(*k);
            }
        }
    }
    a.extend(b.clone());
}
impl Compiler {
    fn defaults(&mut self, n: &Node, mut class: Class, top: bool) -> R<()> {
        let name = get(&n.a, "class", if top { "main" } else { "" });
        if name.is_empty() || top && name != "main" {
            return Err("invalid default class".into());
        }
        for c in n.kids.iter().filter(|c| c.tag != "default") {
            if !matches!(
                c.tag.as_str(),
                "joint"
                    | "geom"
                    | "site"
                    | "position"
                    | "motor"
                    | "velocity"
                    | "general"
                    | "mesh"
                    | "material"
                    | "tendon"
                    | "equality"
            ) {
                return Err(format!("unsupported default {}", c.tag));
            }
            overlay(class.entry(c.tag.clone()).or_default(), &c.a);
        }
        if self.classes.insert(name.into(), class.clone()).is_some() {
            return Err("duplicate default class".into());
        }
        for c in n.kids.iter().filter(|c| c.tag == "default") {
            self.defaults(c, class.clone(), false)?
        }
        Ok(())
    }
    fn resolve(&self, n: &Node, base: &str) -> R<Attr> {
        let name = get(&n.a, "class", base);
        let class = self
            .classes
            .get(name)
            .ok_or_else(|| format!("unknown default class {name}"))?;
        let key = match n.tag.as_str() {
            "connect" | "joint_eq" | "weld" => "equality",
            x => x,
        };
        let mut a = class.get(key).cloned().unwrap_or_default();
        overlay(&mut a, &n.a);
        Ok(a)
    }
    fn axis(&mut self, a: &Attr, key: &str) -> R<Value> {
        attrs(a,"class name type axis pos range limited damping armature ref stiffness springref frictionloss group")?;
        let kind = get(a, "type", "hinge");
        if !matches!(kind, "hinge" | "slide")
            || num(a, "ref", 0.)? != 0.
            || num(a, "stiffness", 0.)? < 0.
            || num(a, "frictionloss", 0.)? != 0.
        {
            return Err(format!("unsupported joint settings for {key}"));
        }
        let angle = if kind == "hinge" { self.angle } else { 1. };
        let limited = match get(a, "limited", "auto") {
            "true" => true,
            "false" => false,
            "auto" => a.contains_key("range"),
            _ => return Err("invalid limited".into()),
        };
        let range = if limited {
            arr(a, "range", Z2)?.map(|v| v * angle)
        } else {
            self.warnings
                .insert("Unlimited scalar axes use native +/-64 travel bounds.".into());
            [-64., 64.]
        };
        let mut out = json!({"stiffness":num(a,"stiffness",0.)?,"springref":num(a,"springref",0.)?*angle,"type":kind,"axis":unit(arr(a,"axis",[0.,0.,1.])?)?,"range":range,"damping":num(a,"damping",0.)?,"armature":num(a,"armature",0.)?,"kp":0.});
        if let Some(name) = a.get("name") {
            if self.joints.insert(name.clone(), key.into()).is_some() {
                return Err("duplicate joint name".into());
            }
            if let Some(s) = self.servos.remove(name) {
                let general = s["_mode"] == "general";
                if general {
                    attrs(&s,"_mode name joint class gear forcelimited forcerange ctrllimited ctrlrange group dyntype gaintype biastype gainprm biasprm")?;
                } else {
                    attrs(&s,"_mode name joint kp kv dampratio class gear forcelimited forcerange ctrllimited ctrlrange group")?;
                }
                if s.contains_key("dampratio") {
                    let ratio = num(&s, "dampratio", 0.)?;
                    if s["_mode"] != "position" || s.contains_key("kv") || ratio < 0. {
                        return Err("invalid position actuator damping ratio".into());
                    }
                    out["dampratio"] = json!(ratio);
                }
                let gear = num(&s, "gear", 1.)?;
                let (gain, kp, kd) = match s["_mode"].as_str() {
                    "general" => {
                        if get(&s, "dyntype", "none") != "none"
                            || get(&s, "gaintype", "fixed") != "fixed"
                        {
                            return Err("stateful or variable gain actuator unsupported".into());
                        }
                        let gain = numbers(get(&s, "gainprm", "1"))?;
                        let mut bias = numbers(get(&s, "biasprm", "0"))?;
                        if !(1..=10).contains(&gain.len()) || !(1..=10).contains(&bias.len()) {
                            return Err("invalid actuator parameter length".into());
                        }
                        bias.resize(3, 0.);
                        match get(&s, "biastype", "none") {
                            "none" => (gain[0], 0., 0.),
                            "affine" if bias[0] == 0. && bias[1] <= 0. && bias[2] <= 0. => {
                                (gain[0], -bias[1], -bias[2])
                            }
                            _ => return Err("unsupported actuator bias".into()),
                        }
                    }
                    "position" => {
                        let p = num(&s, "kp", 1.)?;
                        (p, p, num(&s, "kv", 0.)?)
                    }
                    "velocity" => {
                        let d = num(&s, "kv", 1.)?;
                        (d, 0., d)
                    }
                    _ => (1., 0., 0.),
                };
                out["kp"] = json!(kp * gear * gear);
                out["kd"] = json!(kd * gear * gear);
                out["input_gain"] = json!(gain * gear);
                if get(&s, "ctrllimited", "auto") == "true"
                    || s.contains_key("ctrlrange") && get(&s, "ctrllimited", "auto") != "false"
                {
                    out["control_range"] = json!(arr(&s, "ctrlrange", Z2)?);
                }
                if s.contains_key("forcerange") && get(&s, "forcelimited", "auto") != "false" {
                    let [a, b] = arr(&s, "forcerange", Z2)?;
                    if a != -b {
                        return Err("asymmetric actuator force".into());
                    }
                    out["effort"] = json!(b * gear.abs())
                }
            }
        }
        self.reserve_control(key, &mut out)?;
        let [lo, hi] = if let Some(v) = out.get("control_range") {
            serde_json::from_value::<[f64; 2]>(v.clone()).map_err(|e| e.to_string())?
        } else {
            range
        };
        if lo >= hi {
            return Err("invalid control range".into());
        }
        self.goal.push(0f64.clamp(lo, hi));
        Ok(out)
    }
}
const Z2: [f64; 2] = [0.; 2];

type Piece = (f64, V, [V; 3], Q);
fn diag([x, y, z]: V) -> [V; 3] {
    [[x, 0., 0.], [0., y, 0.], [0., 0., z]]
}
impl Compiler {
    fn geom(&mut self, a: Attr, frame0: Frame, owner: usize, dynamic: bool) -> R<Option<Piece>> {
        attrs(&a,"name class type size rgba material pos quat euler zaxis axisangle fromto density mass friction mesh group condim contype conaffinity")?;
        let kind = get(
            &a,
            "type",
            if a.contains_key("mesh") {
                "mesh"
            } else {
                "sphere"
            },
        );
        let mut f = frame0.compose(frame(&a, self.angle)?);
        let dims = numbers(get(&a, "size", ""))?;
        let r = dims.first().copied().unwrap_or(0.);
        let mut h = 2. * dims.get(1).copied().unwrap_or(0.);
        if a.contains_key("fromto") {
            if !matches!(kind, "cylinder" | "capsule") {
                return Err("fromto requires cylinder or capsule".into());
            }
            let [x, y, z, u, v, w] = arr(&a, "fromto", [0.; 6])?;
            let d = sub([u, v, w], [x, y, z]);
            h = norm(d);
            f = frame0.compose(Frame(add([x, y, z], d.map(|a| a / 2.)), align(d)?));
        }
        if let Some(name) = a.get("name") {
            self.mount("geom", name, owner, f)?;
            if matches!(kind, "sphere" | "cylinder") {
                let m = self.sensor_frames.get_mut(&format!("geom:{name}")).unwrap();
                m["guide"] = json!(kind);
                m["radius"] = json!(r);
            }
        }
        let color = match a.get("material") {
            Some(k) => *self
                .materials
                .get(k)
                .ok_or_else(|| format!("unknown material {k}"))?,
            None => [0.5, 0.5, 0.5, 1.],
        };
        let rgba = arr(&a, "rgba", color)?;
        if !rgba.iter().all(|x| (0.0..=1.).contains(x)) {
            return Err("invalid color".into());
        }
        let friction = numbers(get(&a, "friction", "1"))?;
        if !(1..=3).contains(&friction.len()) {
            return Err("invalid friction".into());
        }
        let density = num(&a, "density", 1000.)?;
        if kind == "plane" && owner != 0 {
            return Err("moving plane unsupported".into());
        }
        let mut capsule = None;
        let mut shape = match kind {
            "box" if dims.len() == 3 && dims.iter().all(|v| *v > 0.) => {
                json!({"kind":"box","size":dims.iter().map(|v|2.*v).collect::<Vec<_>>()})
            }
            "sphere" if r > 0. => json!({"kind":"sphere","radius":r}),
            "plane" if !dynamic => {
                self.warnings
                    .insert("Plane collision uses a finite 200 m square slab, 0.1 m thick.".into());
                f.0 = f.point([0., 0., -0.05]);
                json!({"kind":"box","size":[200.,200.,0.1]})
            }
            "cylinder" | "capsule" if r > 0. && h > 0. => {
                self.warnings
                    .insert("Cylinder sidewalls use native convex facets.".into());
                if kind == "capsule" {
                    self.warnings.insert("Capsules use a cylinder and two spheres for collision with analytical capsule inertia.".into());
                    let cyl = std::f64::consts::PI * r * r * h;
                    let ends = 4. / 3. * std::f64::consts::PI * r * r * r;
                    let m = num(&a, "mass", density * (cyl + ends))?;
                    let mc = m * cyl / (cyl + ends);
                    let me = m - mc;
                    let ix = mc * (3. * r * r + h * h) / 12.
                        + me * (0.4 * r * r + 0.25 * h * h + 0.375 * h * r);
                    capsule = Some((m, f.0, diag([ix, ix, (0.5 * mc + 0.4 * me) * r * r]), f.1));
                }
                json!({"kind":"cylinder","radius":r,"height":h})
            }
            "mesh" => {
                let key = req(&a, "mesh")?;
                let mesh = self
                    .meshes
                    .get(key)
                    .ok_or_else(|| format!("missing mesh {key}"))?;
                self.mesh_bytes += mesh["vertices"].as_array().unwrap().len() * 32
                    + mesh["faces"].as_array().unwrap().len() * 24;
                if self.mesh_bytes > 16_000_000 {
                    return Err("expanded meshes exceed scene budget".into());
                }
                self.warnings.insert(
                    "Mesh collision uses convex hulls. Inferred mesh mass requires a closed mesh."
                        .into(),
                );
                mesh.clone()
            }
            _ => return Err(format!("unsupported geometry or dimensions for {kind}")),
        };
        self.serial += 1;
        let key = a
            .get("name")
            .cloned()
            .unwrap_or_else(|| format!("geom_{}", self.serial));
        shape["id"] = json!(key);
        shape["rgba"] = json!(rgba);
        shape["friction"] = json!(friction[0]);
        shape["pos"] = json!(f.0);
        shape["quat"] = json!(f.1);
        shape["density"] = json!(if a.contains_key("mass") { 1. } else { density });
        let piece = if !dynamic {
            None
        } else if capsule.is_some() {
            capsule
        } else {
            let (m, c, t) = mass::compound(std::slice::from_ref(&shape))?;
            let desired = num(&a, "mass", m)?;
            let k = desired / m;
            if a.contains_key("mass") {
                shape["density"] = json!(k)
            }
            Some((desired, c, t.map(|row| row.map(|x| x * k)), ID))
        };
        let parts = self.bodies[owner]["parts"].as_array_mut().unwrap();
        parts.push(shape);
        if capsule.is_some() {
            self.locked.insert(owner);
            for (idx, z) in [-h / 2., h / 2.].into_iter().enumerate() {
                parts.push(json!({"kind":"sphere","id":format!("{key}_end{idx}"),"radius":r,"rgba":rgba,"friction":friction[0],"pos":f.point([0.,0.,z])}));
            }
        }
        if parts.len() > 512 {
            return Err("too many collision parts".into());
        }
        Ok(piece)
    }
    fn walk(
        &mut self,
        n: &Node,
        base: &str,
        owner: usize,
        frame0: Frame,
        moving: bool,
        pieces: &mut Vec<Piece>,
    ) -> R<()> {
        let mut own = Vec::new();
        let explicit = n
            .kids
            .iter()
            .filter(|x| x.tag == "inertial")
            .collect::<Vec<_>>();
        if explicit.len() > 1 {
            return Err("duplicate inertial".into());
        }
        if let Some(inertia) = explicit.first() {
            self.locked.insert(owner);
            let a = &inertia.a;
            attrs(
                a,
                "mass pos quat axisangle euler zaxis diaginertia fullinertia",
            )?;
            let f = frame0.compose(frame(a, self.angle)?);
            let t = if a.contains_key("fullinertia") {
                if a.contains_key("diaginertia") || f.1 != frame0.1 {
                    return Err("conflicting fullinertia frame".into());
                }
                let [x, y, z, i, j, k] = arr(a, "fullinertia", [0.; 6])?;
                [[x, i, j], [i, y, k], [j, k, z]]
            } else {
                diag(arr(a, "diaginertia", Z)?)
            };
            if moving {
                own.push((num(a, "mass", 0.)?, f.0, t, f.1))
            }
        }
        for child in &n.kids {
            match child.tag.as_str() {
                "geom" => {
                    let a = self.resolve(child, base)?;
                    let mask = |key: &str| -> R<u32> {
                        let raw = get(&a, key, "1");
                        let x = raw.parse::<i64>().map_err(|_| format!("invalid {key}"))?;
                        if !(i32::MIN as i64..=u32::MAX as i64).contains(&x) {
                            return Err(format!("out of range {key}"));
                        }
                        Ok(if self.no_contacts { 0 } else { x as u32 })
                    };
                    let contype = mask("contype")?;
                    let conaffinity = mask("conaffinity")?;
                    let dim = match get(&a, "condim", "3") {
                        "1" => 1,
                        "3" => 3,
                        _ => return Err("unsupported contact dimension".into()),
                    };
                    let scope = if n.tag == "worldbody" {
                        "world"
                    } else {
                        get(&n.a, "name", "")
                    };
                    let exclusions = self.excluded.get(scope).copied().unwrap_or(0);
                    let start = self.bodies[owner]["parts"].as_array().unwrap().len();
                    if let Some(p) = self.geom(a, frame0, owner, moving && explicit.is_empty())? {
                        own.push(p)
                    }
                    for part in &mut self.bodies[owner]["parts"].as_array_mut().unwrap()[start..] {
                        if contype != 1 {
                            part["contype"] = json!(contype);
                        }
                        if conaffinity != 1 {
                            part["conaffinity"] = json!(conaffinity);
                        }
                        if dim != 3 {
                            part["condim"] = json!(dim);
                        }
                        if exclusions != 0 {
                            part["exclusion_mask"] = json!(exclusions);
                        }
                    }
                }
                "body" => self.body(child, base, owner, frame0, moving, pieces)?,
                "joint" | "freejoint" | "inertial" if n.tag == "body" => {}
                "site" => {
                    let a = self.resolve(child, base)?;
                    attrs(
                        &a,
                        "name class pos quat euler axisangle zaxis size type group rgba material",
                    )?;
                    if let Some(name) = a.get("name") {
                        self.mount("site", name, owner, frame0.compose(frame(&a, self.angle)?))?;
                    }
                }
                "camera" | "light" => {
                    self.warnings
                        .insert(format!("{} markers are not imported.", child.tag));
                }
                k => return Err(format!("unsupported <{k}> in {}", n.tag)),
            }
        }
        if !own.is_empty() {
            if moving && self.fluid_enabled {
                let props = mass::weld(own.clone())?;
                let sections = &mut self.bodies[owner]["fluid_sections"];
                if sections.is_null() {
                    *sections = json!([]);
                }
                sections.as_array_mut().unwrap().push(json!(props));
            }
            pieces.extend(own);
        }
        Ok(())
    }
    fn body(
        &mut self,
        n: &Node,
        base: &str,
        owner: usize,
        parent: Frame,
        moving: bool,
        pieces: &mut Vec<Piece>,
    ) -> R<()> {
        attrs(
            &n.a,
            "name childclass pos quat euler axisangle zaxis gravcomp",
        )?;
        let class = get(&n.a, "childclass", base);
        if !self.classes.contains_key(class) {
            return Err(format!("unknown childclass {class}"));
        }
        let f = parent.compose(frame(&n.a, self.angle)?);
        self.serial += 1;
        let name =
            n.a.get("name")
                .cloned()
                .unwrap_or_else(|| format!("body_{}", self.serial));
        if !self.names.insert(name.clone()) {
            return Err(format!("duplicate body {name}"));
        }
        let mut axes = vec![];
        for a in &n.kids {
            if a.tag == "joint" {
                axes.push(self.resolve(a, class)?)
            }
            if a.tag == "freejoint" {
                attrs(&a.a, "name")?;
                axes.push(Map::from([("type".into(), "free".into())]))
            }
        }
        if axes.is_empty() {
            self.mount("xbody", &name, owner, f)?;
            if n.a.contains_key("gravcomp") {
                return Err("fixed child gravcomp unsupported".into());
            }
            return self.walk(n, class, owner, f, moving, pieces);
        }
        if self.bodies.len() > 512 {
            return Err("body limit exceeded".into());
        }
        let pivot = arr(&axes[0], "pos", Z)?;
        let kind = get(&axes[0], "type", "hinge");
        let free = matches!(kind, "free" | "ball");
        let joint = if free {
            attrs(&axes[0], "type pos name class")?;
            if moving || axes.len() != 1 || kind == "free" && pivot != Z {
                return Err("free and ball joints require an independent root".into());
            }
            if kind == "ball" {
                json!({"type":"ball","anchor":pivot})
            } else {
                json!({"type":"free"})
            }
        } else {
            let mut list = vec![];
            for (i, a) in axes.iter().enumerate() {
                if arr(a, "pos", Z)? != pivot {
                    return Err("compound joints need a common pivot".into());
                }
                let key = if i + 1 == axes.len() {
                    name.clone()
                } else {
                    format!("{name}:{i}")
                };
                list.push(self.axis(a, &key)?)
            }
            if list.len() == 1 {
                list.remove(0)
            } else {
                json!({"type":"compound","axes":list})
            }
        };
        let shift = if free { Z } else { pivot };
        let mut b = json!({"id":name,"joint":joint,"pos":f.point(shift),"quat":f.1,"parts":[],"gravcomp":num(&n.a,"gravcomp",0.)?});
        if moving {
            if matches!(
                self.bodies[owner]["joint"]["type"].as_str(),
                Some("free" | "ball")
            ) {
                return Err("articulated children on floating bases unsupported".into());
            }
            b["parent"] = self.bodies[owner]["id"].clone();
        }
        let index = self.bodies.len();
        self.bodies.push(b);
        self.mount("xbody", &name, index, Frame(shift.map(|x| -x), ID))?;
        self.frames
            .insert(name.clone(), Frame(shift.map(|x| -x), ID));
        let mut parts = vec![];
        self.walk(
            n,
            class,
            index,
            Frame(shift.map(|x| -x), ID),
            true,
            &mut parts,
        )?;
        if parts.is_empty() {
            return Err(format!("missing mass for {name}"));
        }
        if self.bodies[index]["fluid_sections"]
            .as_array()
            .map_or(0, Vec::len)
            < 2
        {
            self.bodies[index]
                .as_object_mut()
                .unwrap()
                .remove("fluid_sections");
        } else {
            self.locked.insert(index);
        }
        let (m, c, t) = mass::weld(parts)?;
        if self.locked.contains(&index) {
            self.bodies[index]["inertial"] = json!({"mass":m,"com":c,"tensor":t});
        }
        Ok(())
    }
}

fn compile(xml: &str, read: &dyn Fn(&str) -> R<Vec<u8>>) -> R<String> {
    let mut files = Files {
        read,
        seen: Set::new(),
        budget: 32 * 1024 * 1024,
        nodes: 0,
    };
    let root = files.parse(xml, 0)?;
    if root.tag != "mujoco" {
        return Err("expected <mujoco>".into());
    }
    let mut c = Compiler {
        angle: std::f64::consts::PI / 180.,
        ..Default::default()
    };
    let mut dt = 0.002;
    let mut integrator = "Euler";
    let mut fluid = json!({"wind":Z,"density":0.0,"viscosity":0.0});
    let mut magnetic = [0., -0.5, 0.];
    let mut gravity = [0., 0., -9.81];
    let mut ratio = 1.;
    let mut dir = "";
    let mut disable_gravity = false;
    let mut exclude_count = 0;
    let mut worlds = Vec::new();
    let mut cone = "pyramidal";
    for n in &root.kids {
        match n.tag.as_str() {
            "compiler" => {
                attrs(
                    &n.a,
                    "angle eulerseq meshdir texturedir assetdir autolimits coordinate",
                )?;
                if get(&n.a, "eulerseq", "xyz") != "xyz"
                    || get(&n.a, "coordinate", "local") != "local"
                    || get(&n.a, "autolimits", "true") != "true"
                {
                    return Err("requires local xyz compiler and autolimits".into());
                }
                c.angle = match get(&n.a, "angle", "degree") {
                    "degree" => std::f64::consts::PI / 180.,
                    "radian" => 1.,
                    _ => return Err("invalid compiler angle".into()),
                };
                dir = get(&n.a, "meshdir", get(&n.a, "assetdir", ""));
            }
            "option" => {
                attrs(
                    &n.a,
                    "timestep jacobian density viscosity wind magnetic gravity integrator cone impratio iterations tolerance solver",
                )?;
                if let Some(j) = n.a.get("jacobian") {
                    if !matches!(j.as_str(), "dense" | "sparse" | "auto") {
                        return Err("invalid jacobian".into());
                    }
                    c.warnings
                        .insert("Native solver selects its own Jacobian storage.".into());
                }
                integrator = get(&n.a, "integrator", integrator);
                if !matches!(integrator, "Euler" | "RK4" | "implicitfast" | "implicit") {
                    return Err(format!("unsupported integrator {integrator}"));
                }
                cone = get(&n.a, "cone", cone);
                if !matches!(cone, "pyramidal" | "elliptic") {
                    return Err(format!("unsupported cone {cone}"));
                }
                for flag in &n.kids {
                    if flag.tag != "flag" || !flag.kids.is_empty() {
                        return Err("invalid option flag".into());
                    }
                    for (name, value) in &flag.a {
                        let enabled = match value.as_str() {
                            "enable" => true,
                            "disable" => false,
                            _ => return Err(format!("invalid flag {name}")),
                        };
                        match name.as_str() {
                            "gravity" => disable_gravity = !enabled,
                            "contact" => c.no_contacts = !enabled,
                            "island" if enabled => {}
                            "energy" | "multiccd" => {
                                if enabled {
                                    c.warnings.insert(format!(
                                        "Native engine uses its own {name} settings."
                                    ));
                                }
                            }
                            _ => return Err(format!("unsupported option flag {name}")),
                        }
                    }
                }
                if ["solver", "iterations", "tolerance"]
                    .iter()
                    .any(|k| n.a.contains_key(*k))
                {
                    c.warnings.insert(
                        "Solver settings use native iteration and convergence rules.".into(),
                    );
                }
                dt = num(&n.a, "timestep", dt)?;
                gravity = arr(&n.a, "gravity", gravity)?;
                magnetic = arr(&n.a, "magnetic", magnetic)?;
                for k in ["density", "viscosity"] {
                    if n.a.contains_key(k) {
                        let d = num(&n.a, k, 0.)?;
                        if d < 0. {
                            return Err(format!("negative fluid {k}"));
                        }
                        fluid[k] = json!(d);
                    }
                }
                if n.a.contains_key("wind") {
                    fluid["wind"] = json!(arr(&n.a, "wind", Z)?);
                }
                ratio = num(&n.a, "impratio", ratio)?;
            }
            "contact" => {
                for pair in &n.kids {
                    if pair.tag != "exclude" {
                        return Err(format!("unsupported contact {}", pair.tag));
                    }
                    attrs(&pair.a, "name body1 body2")?;
                    let a = req(&pair.a, "body1")?;
                    let b = req(&pair.a, "body2")?;
                    if a == b || exclude_count >= 32 {
                        return Err("invalid or excessive body exclusions".into());
                    }
                    for id in [a, b] {
                        *c.excluded.entry(id.to_owned()).or_default() |= 1u32 << exclude_count;
                    }
                    exclude_count += 1;
                }
            }
            "worldbody" => {
                attrs(&n.a, "")?;
                worlds.push(n);
            }
            "default" => c.defaults(n, Map::new(), true)?,
            "asset" | "actuator" | "equality" | "sensor" | "tendon" => {}
            "visual" | "statistic" | "size" => {
                c.warnings
                    .insert(format!("Native engine uses its own {} settings.", n.tag));
            }
            k => return Err(format!("unsupported MJCF section {k}")),
        }
    }
    c.classes.entry("main".into()).or_default();
    for section in &root.kids {
        if section.tag == "actuator" {
            for a in &section.kids {
                if !matches!(
                    a.tag.as_str(),
                    "motor" | "position" | "velocity" | "general"
                ) {
                    return Err(format!("unsupported actuator {}", a.tag));
                }
                let mut s = c.resolve(a, "main")?;
                if a.tag == "general" && s.contains_key("tendon") {
                    return Err("general tendon drive unsupported".into());
                }
                s.insert("_mode".into(), a.tag.clone());
                if s.contains_key("tendon") {
                    c.pending.push(s);
                    continue;
                }
                if c.servos.insert(req(&s, "joint")?.to_owned(), s).is_some() {
                    return Err("multiple drives per axis".into());
                }
            }
        }
        if section.tag == "asset" {
            for node in &section.kids {
                let a = c.resolve(node, "main")?;
                match node.tag.as_str() {
                    "material" => {
                        let key = req(&a, "name")?.to_string();
                        if c.materials
                            .insert(key, arr(&a, "rgba", [0.5, 0.5, 0.5, 1.])?)
                            .is_some()
                        {
                            return Err("duplicate material".into());
                        }
                        if a.keys()
                            .any(|k| !matches!(k.as_str(), "name" | "class" | "rgba"))
                        {
                            c.warnings.insert("Materials import RGBA only.".into());
                        }
                    }
                    "texture" => {
                        c.warnings.insert("Image textures are omitted.".into());
                    }
                    "mesh" => {
                        let (key, mesh) = mesh_asset(&a, &mut files, dir)?;
                        if c.meshes.insert(key, mesh).is_some() {
                            return Err("duplicate mesh".into());
                        }
                    }
                    x => return Err(format!("unsupported asset {x}")),
                }
            }
        }
    }
    c.bodies.push(json!({"id":"__world","parts":[]}));
    c.names.insert("__world".into());
    if worlds.is_empty() {
        return Err("missing worldbody".into());
    }
    c.fluid_enabled = fluid["density"].as_f64().unwrap_or_default() > 0.
        || fluid["viscosity"].as_f64().unwrap_or_default() > 0.;
    for world in worlds {
        c.walk(world, "main", 0, Frame(Z, ID), false, &mut vec![])?;
    }
    if disable_gravity {
        gravity = Z;
    }
    for key in c.excluded.keys() {
        if key != "world" && !c.names.contains(key) {
            return Err(format!("unknown excluded body {key}"));
        }
    }
    if !c.servos.is_empty() {
        return Err("unresolved actuator".into());
    }
    if c.bodies[0]["parts"].as_array().unwrap().is_empty() {
        c.bodies.remove(0);
    }
    if c.bodies.is_empty() {
        return Err("empty scene".into());
    }
    let mut proxies = Map::new();
    for b in &c.bodies {
        for p in b["parts"].as_array().unwrap() {
            if p["kind"] == "mesh" {
                proxies.insert(p["id"].as_str().unwrap().to_owned(), "convex_hull");
            }
        }
    }
    if !c.pending.is_empty() {
        return Err("not enough free scalar control slots for tendon actuators".into());
    }
    let tendons = c.compile_tendons(&root)?;
    let sensors = c.sensors(&root)?;
    let mut used: std::collections::HashSet<_> = sensors
        .iter()
        .flat_map(|s| [s["frame"].as_str(), s["reference"].as_str()])
        .flatten()
        .collect();
    for t in &tendons {
        if let Some(segments) = t["segments"].as_array() {
            for s in segments {
                used.insert(s["a"].as_str().unwrap());
                used.insert(s["b"].as_str().unwrap());
                used.extend(
                    [s["wrap"].as_str(), s["side"].as_str()]
                        .into_iter()
                        .flatten(),
                );
            }
        }
    }
    c.sensor_frames
        .retain(|name, _| used.contains(name.as_str()));
    let mut doc = json!({"fluid":fluid,"tendons":tendons,"integrator":integrator,"magnetic":magnetic,"sensors":sensors,"sensor_frames":c.sensor_frames,"name":get(&root.a,"model","MJCF"),"dt":dt,"gravity":gravity,"bodies":c.bodies,
 "mjcf":{"joints":c.joints,"warnings":c.warnings},"rotation_integrator":"euler","friction_mix":"max",
 "contact_response":{"time_constant":0.02_f64.max(2.*dt),"damping_ratio":1.,"cone":if cone=="elliptic"{"elliptic"}else{"pyramid"}},"impratio":ratio,
 "task":{"goal":c.goal,"horizon":100,"tolerance":0.01},"collision_proxies":proxies});
    let mut eqs = vec![];
    for s in root.kids.iter().filter(|n| n.tag == "equality") {
        for n in &s.kids {
            let mut a = c
                .classes
                .get(get(&n.a, "class", "main"))
                .ok_or("unknown equality class")?
                .get("equality")
                .cloned()
                .unwrap_or_default();
            overlay(&mut a, &n.a);
            let mut e = json!({"type":n.tag,"solref":arr(&a,"solref",[0.02,1.])?,"solimp":arr(&a,"solimp",[0.9,0.95,0.001,0.5,2.])?});
            if n.tag == "joint" {
                attrs(&a, "class name joint1 joint2 solref solimp polycoef")?;
                e["a"] = json!(c.joints.get(req(&a, "joint1")?).ok_or("unknown joint1")?);
                if let Some(k) = a.get("joint2") {
                    e["b"] = json!(c.joints.get(k).ok_or("unknown joint2")?)
                }
                e["polycoef"] = json!(arr(&a, "polycoef", [0., 1., 0., 0., 0.])?);
            } else if matches!(n.tag.as_str(), "connect" | "weld") {
                attrs(
                    &a,
                    "class name body1 body2 anchor torquescale solref solimp",
                )?;
                let first = req(&a, "body1")?;
                let second = a.get("body2").map(String::as_str);
                e["a"] = json!(first);
                if let Some(k) = second {
                    e["b"] = json!(k)
                }
                let anchor = arr(&a, "anchor", Z)?;
                let local = |k: &str| {
                    c.frames
                        .get(k)
                        .map(|f| f.point(anchor))
                        .ok_or_else(|| format!("unknown moving body {k}"))
                };
                let temp =
                    crate::scene::compile(&serde_json::to_vec(&doc).map_err(|e| e.to_string())?)?;
                let index = |k: &str| {
                    temp.joints
                        .iter()
                        .position(|x| x == k)
                        .or_else(|| {
                            temp.free
                                .iter()
                                .find(|x| x.0 == k)
                                .map(|x| temp.joints.len() + x.1)
                        })
                        .ok_or("invalid equality body")
                };
                let i = index(first)?;
                let j = second.map(index).transpose()?;
                let (pa, pb) = if n.tag == "connect" {
                    let x = local(first)?;
                    (x, temp.world.matching_anchor(i, x, j)?)
                } else {
                    e["torquescale"] = json!(num(&a, "torquescale", 1.)?);
                    if let Some(k) = second {
                        let x = local(k)?;
                        (temp.world.matching_anchor(j.unwrap(), x, Some(i))?, x)
                    } else {
                        (Z, temp.world.matching_anchor(i, Z, None)?)
                    }
                };
                e["local_a"] = json!(pa);
                e["local_b"] = json!(pb);
            } else {
                return Err(format!("unsupported equality {}", n.tag));
            }
            eqs.push(e);
            if eqs.len() > 8 {
                return Err("too many equalities".into());
            }
        }
    }
    doc["equalities"] = json!(eqs);
    studio_ids(&mut doc)?;
    let raw = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
    crate::graph::transaction(&raw, "{}")?;
    crate::scene::compile(raw.as_bytes())?;
    Ok(raw)
}
pub fn from_upload(xml: &str, files: &HashMap<String, &[u8]>) -> R<String> {
    compile(xml, &|name| {
        let key = Path::new(name)
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid attachment")?;
        files
            .get(key)
            .map(|b| b.to_vec())
            .ok_or_else(|| format!("missing attachment {key}"))
    })
}
pub fn from_file(path: &Path) -> R<String> {
    with_local_files(path, compile)
}
fn with_local_files<T>(
    path: &Path,
    compile: impl FnOnce(&str, &dyn Fn(&str) -> R<Vec<u8>>) -> R<T>,
) -> R<T> {
    let file = path.canonicalize().map_err(|e| e.to_string())?;
    let root = file.parent().ok_or("invalid MJCF path")?;
    if fs::metadata(&file).map_err(|e| e.to_string())?.len() > 4 * 1024 * 1024 {
        return Err("MJCF exceeds 4 MiB".into());
    }
    let xml = fs::read_to_string(&file).map_err(|e| e.to_string())?;
    compile(&xml, &|name| {
        let p = root
            .join(name)
            .canonicalize()
            .map_err(|e| format!("{name}: {e}"))?;
        if !p.starts_with(root)
            || !p.is_file()
            || fs::metadata(&p).map_err(|e| e.to_string())?.len() > 32 * 1024 * 1024
        {
            return Err("invalid local asset".into());
        }
        fs::read(p).map_err(|e| e.to_string())
    })
}
pub fn read_scene(path: impl AsRef<Path>) -> R<String> {
    let p = path.as_ref();
    if p.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| matches!(s.to_ascii_lowercase().as_str(), "mjcf" | "xml"))
    {
        from_file(p)
    } else {
        fs::read_to_string(p).map_err(|e| e.to_string())
    }
}
// Studio identifiers are shared across bodies and parts. Keep a reversible
// name map when MJCF names use punctuation or overlap across namespaces.
fn studio_ids(doc: &mut Value) -> R<()> {
    let mut used = Set::new();
    let mut remap = Map::new();
    let mut sources = Map::new();
    let mut serial = 0;
    let mut allocate = |s: &str| {
        let mut name = s.to_string();
        if s.len() > 46
            || !s.starts_with(|c: char| c.is_ascii_alphabetic())
            || !s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || used.contains(s)
        {
            loop {
                serial += 1;
                name = format!("mj_{serial}");
                if !used.contains(&name) {
                    break;
                }
            }
            sources.insert(name.clone(), s.to_owned());
        }
        used.insert(name.clone());
        name
    };
    let mut proxies = Map::new();
    for b in doc["bodies"].as_array_mut().unwrap() {
        let id = b["id"].as_str().unwrap().to_owned();
        let new = allocate(&id);
        remap.insert(id, new.clone());
        b["id"] = json!(new);
        for part in b["parts"].as_array_mut().unwrap() {
            let key = allocate(part["id"].as_str().unwrap());
            if part["kind"] == "mesh" {
                proxies.insert(key.clone(), "convex_hull");
            }
            part["id"] = json!(key);
        }
    }
    let rename = |v: &mut Value| -> R<()> {
        let name = v.as_str().ok_or("invalid joint key")?;
        if let Some(key) = remap.get(name) {
            *v = json!(key);
        } else if let Some((id, index)) = name.rsplit_once(':') {
            *v = json!(format!(
                "{}:{index}",
                remap.get(id).ok_or("missing compound id")?
            ));
        } else {
            return Err("unknown reference".into());
        }
        Ok(())
    };
    for b in doc["bodies"].as_array_mut().unwrap() {
        if let Some(k) = b.get_mut("parent") {
            rename(k)?
        }
    }
    for mount in doc["sensor_frames"].as_object_mut().unwrap().values_mut() {
        if !mount["owner"].is_null() {
            rename(&mut mount["owner"])?
        }
    }
    for t in doc["tendons"].as_array_mut().unwrap() {
        if let Some(terms) = t.get_mut("coefficients").and_then(Value::as_array_mut) {
            for term in terms {
                rename(&mut term["joint"])?;
            }
        }
        if let Some(d) = t.get_mut("drive") {
            rename(&mut d["slot"])?;
        }
    }
    for sensor in doc["sensors"].as_array_mut().unwrap() {
        if let Some(k) = sensor.get_mut("joint") {
            rename(k)?
        }
    }
    for e in doc["equalities"].as_array_mut().unwrap() {
        rename(&mut e["a"])?;
        if let Some(k) = e.get_mut("b") {
            rename(k)?
        }
    }
    for k in doc["mjcf"]["joints"].as_object_mut().unwrap().values_mut() {
        rename(k)?
    }
    doc["mjcf"]["original_names"] = json!(sources);
    doc["collision_proxies"] = json!(proxies);
    Ok(())
}

impl Compiler {
    fn mount(&mut self, kind: &str, name: &str, owner: usize, f: Frame) -> R<()> {
        let parent = if owner == 0 {
            Value::Null
        } else {
            self.bodies[owner]["id"].clone()
        };
        let key = format!("{kind}:{name}");
        if self
            .sensor_frames
            .insert(key.clone(), json!({"owner":parent,"pos":f.0,"quat":f.1}))
            .is_some()
        {
            return Err(format!("duplicate sensor mount {key}"));
        }
        Ok(())
    }
    fn sensors(&self, root: &Node) -> R<Vec<Value>> {
        let mut out = vec![];
        for group in root.kids.iter().filter(|n| n.tag == "sensor") {
            for n in &group.kids {
                let a = &n.a;
                let tag = n.tag.as_str();
                let name = a
                    .get("name")
                    .cloned()
                    .unwrap_or_else(|| format!("{tag}_{}", out.len()));
                let mut channel = json!({"name":name,"type":tag,"cutoff":num(a,"cutoff",0.)?});
                if num(a, "noise", 0.)? != 0. {
                    return Err("stochastic sensors unsupported".into());
                }
                match tag {
                    "clock" => attrs(a, "name cutoff noise")?,
                    "tendonpos" | "tendonvel" => {
                        attrs(a, "name tendon cutoff noise")?;
                        channel["tendon"] = json!(req(a, "tendon")?);
                    }
                    "jointpos" | "jointvel" => {
                        attrs(a, "name joint cutoff noise")?;
                        channel["joint"] = json!(self
                            .joints
                            .get(req(a, "joint")?)
                            .ok_or("unknown sensor joint")?);
                    }
                    "gyro" | "velocimeter" | "magnetometer" | "rangefinder" => {
                        attrs(a, "name site cutoff noise")?;
                        channel["frame"] = json!(format!("site:{}", req(a, "site")?));
                    }
                    "framepos" | "framequat" | "framexaxis" | "frameyaxis" | "framezaxis"
                    | "framelinvel" | "frameangvel" => {
                        attrs(a, "name objtype objname reftype refname cutoff noise")?;
                        channel["frame"] =
                            json!(format!("{}:{}", req(a, "objtype")?, req(a, "objname")?));
                        if a.contains_key("refname") || a.contains_key("reftype") {
                            channel["reference"] =
                                json!(format!("{}:{}", req(a, "reftype")?, req(a, "refname")?));
                        }
                    }
                    _ => return Err(format!("unsupported sensor {tag}")),
                }
                out.push(channel);
            }
        }
        Ok(out)
    }
}

impl Compiler {
    fn compile_tendons(&mut self, root: &Node) -> R<Vec<Value>> {
        let mut out = Vec::new();
        for group in root.kids.iter().filter(|g| g.tag == "tendon") {
            for node in &group.kids {
                let mut a = self
                    .classes
                    .get(get(&node.a, "class", "main"))
                    .ok_or("unknown tendon class")?
                    .get("tendon")
                    .cloned()
                    .unwrap_or_default();
                overlay(&mut a, &node.a);
                attrs(&a,"class name stiffness damping springlength armature limited frictionloss width rgba material group")?;
                if !matches!(get(&a, "limited", "auto"), "false" | "auto")
                    || num(&a, "frictionloss", 0.)? != 0.
                {
                    return Err("unsupported tendon limit or dry friction".into());
                }
                let name = a
                    .get("name")
                    .cloned()
                    .unwrap_or_else(|| format!("tendon_{}", out.len()));
                let mut t = json!({"name":name,"stiffness":num(&a,"stiffness",0.)?,"damping":num(&a,"damping",0.)?,"armature":num(&a,"armature",0.)?});
                if let Some(s) = a.get("springlength") {
                    match numbers(s)?.as_slice() {
                        [-1.] | [-1., -1.] => {}
                        [v] => t["springlength"] = json!(v),
                        [l, h] => t["springlength"] = json!([l, h]),
                        _ => return Err("expected one or two spring lengths".into()),
                    }
                }
                if let Some(d) = self.tendon_drives.remove(&name) {
                    t["drive"] = d;
                }
                let mut path = vec![];
                match node.tag.as_str() {
                    "fixed" => {
                        for j in &node.kids {
                            if j.tag != "joint" {
                                return Err("expected fixed tendon joint".into());
                            }
                            attrs(&j.a, "joint coef")?;
                            let key = self
                                .joints
                                .get(req(&j.a, "joint")?)
                                .ok_or("unknown fixed tendon joint")?;
                            req(&j.a, "coef")?;
                            path.push(json!({"joint":key,"coef":num(&j.a,"coef",0.)?}));
                        }
                        t["coefficients"] = json!(path);
                    }
                    "spatial" => {
                        let mut guide = None;
                        let mut last = None::<String>;
                        let mut divisor = 1.;
                        let mut count = 0;
                        for step in &node.kids {
                            match step.tag.as_str() {
                                "site" => {
                                    attrs(&step.a, "site")?;
                                    let key = format!("site:{}", req(&step.a, "site")?);
                                    if !self.sensor_frames.contains_key(&key) {
                                        return Err(format!("unknown tendon {key}"));
                                    }
                                    if let Some(prev) = last.replace(key.clone()) {
                                        let mut segment =
                                            json!({"a":prev,"b":key,"divisor":divisor});
                                        if let Some((geom, side)) = guide.take() {
                                            segment["wrap"] = json!(geom);
                                            if let Some(key) = side {
                                                segment["side"] = json!(key);
                                            }
                                        }
                                        path.push(segment);
                                    }
                                    count += 1;
                                }
                                "geom" => {
                                    attrs(&step.a, "geom sidesite")?;
                                    if last.is_none() || guide.is_some() {
                                        return Err("guide requires one site on either side".into());
                                    }
                                    let geom = format!("geom:{}", req(&step.a, "geom")?);
                                    if self
                                        .sensor_frames
                                        .get(&geom)
                                        .and_then(|m| m.get("guide"))
                                        .is_none()
                                    {
                                        return Err(format!(
                                            "expected sphere or cylinder guide {geom}"
                                        ));
                                    }
                                    let side = step.a.get("sidesite").map(|s| format!("site:{s}"));
                                    if side
                                        .as_ref()
                                        .is_some_and(|s| !self.sensor_frames.contains_key(s))
                                    {
                                        return Err("unknown tendon side site".into());
                                    }
                                    guide = Some((geom, side));
                                }
                                "pulley" => {
                                    if guide.is_some() {
                                        return Err("missing guide endpoint".into());
                                    }
                                    attrs(&step.a, "divisor")?;
                                    if count < 2 {
                                        return Err("missing pulley branch".into());
                                    }
                                    count = 0;
                                    last = None;
                                    divisor = num(&step.a, "divisor", 0.)?;
                                }
                                k => return Err(format!("unsupported spatial tendon element {k}")),
                            }
                        }
                        if count < 2 || guide.is_some() {
                            return Err("incomplete spatial path".into());
                        }
                        t["segments"] = json!(path);
                    }
                    _ => return Err("invalid tendon type".into()),
                }
                out.push(t);
            }
        }
        if !self.tendon_drives.is_empty() {
            return Err("unresolved tendon actuator".into());
        }
        Ok(out)
    }
    fn reserve_control(&mut self, key: &str, out: &mut Value) -> R<()> {
        if out.get("input_gain").is_some() || self.pending.is_empty() {
            return Ok(());
        }
        let s = self.pending.remove(0);
        attrs(&s,"_mode name tendon kp kv class gear forcelimited forcerange ctrllimited ctrlrange group")?;
        let name = req(&s, "tendon")?;
        let gear = num(&s, "gear", 1.)?;
        let (gain, p, d) = match s["_mode"].as_str() {
            "position" => {
                let k = num(&s, "kp", 1.)?;
                (k, k, num(&s, "kv", 0.)?)
            }
            "velocity" => {
                let k = num(&s, "kv", 1.)?;
                (k, 0., k)
            }
            _ => (1., 0., 0.),
        };
        let mut drive = json!({"slot":key,"gain":gain*gear,"kp":p*gear*gear,"kd":d*gear*gear});
        if get(&s, "forcelimited", "auto") == "true"
            || s.contains_key("forcerange") && get(&s, "forcelimited", "auto") != "false"
        {
            let [lo, hi] = arr(&s, "forcerange", Z2)?;
            if lo != -hi || hi <= 0. {
                return Err("expected symmetric tendon force range".into());
            }
            drive["limit"] = json!(hi * gear.abs());
        }
        if self.tendon_drives.insert(name.to_string(), drive).is_some() {
            return Err("multiple drives on one tendon".into());
        }
        out["input_gain"] = json!(0.);
        if get(&s, "ctrllimited", "auto") == "true"
            || s.contains_key("ctrlrange") && get(&s, "ctrllimited", "auto") != "false"
        {
            out["control_range"] = json!(arr(&s, "ctrlrange", Z2)?);
        }
        Ok(())
    }
}

// Modified Rust port of mjCMesh::ApplyTransformations in user_mesh.cc,
// MuJoCo 3.3.1, Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Geometry stays in the asset frame. Body inertia is integrated separately.
fn mesh_asset(a: &Attr, files: &mut Files<'_>, dir: &str) -> R<(String, Value)> {
    use emb_geometry::{hull, solid};
    attrs(
        a,
        "name class file scale vertex face refpos refquat inertia",
    )?;
    let mode = get(a, "inertia", "legacy");
    if !matches!(mode, "legacy" | "exact" | "convex" | "shell") {
        return Err("invalid mesh inertia".into());
    }
    let scale = arr(a, "scale", [1.; 3])?;
    if scale.contains(&0.) {
        return Err("zero mesh scale".into());
    }
    let origin = arr(a, "refpos", Z)?;
    let [w, x, y, z] = unit(arr(a, "refquat", ID)?)?;
    let (name, mut vertices, mut faces) = if a.contains_key("file") {
        if a.contains_key("vertex") || a.contains_key("face") {
            return Err("ambiguous mesh sources".into());
        }
        let file = req(a, "file")?;
        let path = if dir.is_empty() {
            file.into()
        } else {
            format!("{}/{file}", dir.trim_end_matches('/'))
        };
        let bytes = files.bytes(&path)?;
        let file = Path::new(file);
        let fmt = file
            .extension()
            .and_then(|x| x.to_str())
            .ok_or("mesh format")?
            .to_ascii_lowercase();
        let key = get(
            a,
            "name",
            file.file_stem()
                .and_then(|x| x.to_str())
                .ok_or("mesh name")?,
        );
        let (v, t) = asset::decode(&bytes, &fmt, [1.; 3], false, None)?;
        (key, v, t)
    } else {
        let nums = numbers(req(a, "vertex")?)?;
        if !(12..=900_000).contains(&nums.len()) || nums.len() % 3 != 0 {
            return Err("expected at least four mesh points in xyz triples".into());
        }
        let v: Vec<V> = nums.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
        let mut t = vec![];
        if a.contains_key("face") {
            let mut words = req(a, "face")?.split_whitespace();
            while let Some(first) = words.next() {
                if t.len() >= 600_000 {
                    return Err("too many mesh faces".into());
                }
                let parse = |s: &str| {
                    s.parse::<usize>()
                        .ok()
                        .filter(|i| *i < v.len())
                        .ok_or("mesh triangle index out of bounds")
                };
                t.push([
                    parse(first)?,
                    parse(words.next().ok_or("incomplete triangle")?)?,
                    parse(words.next().ok_or("incomplete triangle")?)?,
                ]);
            }
        }
        (req(a, "name")?, v, t)
    };
    if name.is_empty() {
        return Err("missing mesh name".into());
    }
    for p in &mut vertices {
        let local = rot([w, -x, -y, -z], sub(*p, origin));
        *p = std::array::from_fn(|i| local[i] * scale[i]);
        if !p.iter().all(|x| x.is_finite()) {
            return Err("mesh transformation overflow".into());
        }
    }
    let (v, t) = if faces.is_empty() {
        hull::hull(vertices)?
    } else {
        // MuJoCo file loaders fix winding for reflections. Inline exact faces
        // are authored directly in the transformed coordinate handedness.
        if (a.contains_key("file") || mode != "exact")
            && scale.iter().filter(|&&d| d < 0.).count() % 2 != 0
        {
            for f in &mut faces {
                f.swap(1, 2);
            }
        }
        solid::transform((vertices, faces), [1.; 3], ID, Z)?
    };
    Ok((
        name.into(),
        json!({"kind":"mesh","vertices":v,"faces":t,"mesh_inertia":mode}),
    ))
}

mod core2;
pub use core2::{compile_core2, compile_core2_file};
