//! Strict standalone MJCF reader for explicit-inertia articulated models.
//! Reuses the existing bounded XML parser. Unknown physics is rejected.
use super::*;
#[derive(Default)]
struct Tree {
    names: Map<String, usize>,
    home: Vec<Frame>,
    sites: Map<String, Value>,
    meshes: Map<String, Value>,
    rules: Vec<Value>,
    colliders: Vec<Collider>,
    visuals: Vec<Value>,
    bodies: Vec<Value>,
    joints: Vec<Value>,
    ids: Map<String, usize>,
    q: Vec<f64>,
    spring: Vec<f64>,
    damping: Vec<f64>,
    arm: Vec<f64>,
}
impl Tree {
    fn body(&mut self, node: &Node, parent: usize, angle: f64) -> R<()> {
        attrs(&node.a, "name pos quat euler axisangle zaxis")?;
        let Frame(pos, quat) = frame(&node.a, angle)?;
        let id = self.bodies.len();
        if let Some(name) = node.a.get("name") {
            if self.names.insert(name.clone(), id).is_some() {
                return Err("duplicate body name".into());
            }
        }
        self.home.push(self.home[parent].compose(Frame(pos, quat)));
        let mut inert = None;
        let mut solids = vec![];
        let mut nested = false;
        for child in &node.kids {
            let a = &child.a;
            if child.tag != "body" && !child.kids.is_empty() {
                return Err("unexpected nested MJCF element".into());
            }
            match child.tag.as_str() {
                "light" | "camera" => (),
                "site" => self.site(a, id, angle)?,
                "freejoint" => {
                    attrs(a, "name")?;
                    if parent != 0 {
                        return Err("freejoint must attach to world".into());
                    }
                    self.joints
                        .push(json!({"body":id,"kind":0,"axis":[0.,0.,1.],"pos":Z,"stiffness":0.}));
                    self.q.extend(pos);
                    self.q.extend(quat);
                    self.spring.extend(pos);
                    self.spring.extend(quat);
                    self.arm.extend([0.; 6]);
                    self.damping.extend([0.; 6]);
                }
                "body" => nested = true,
                "geom" => {
                    if let Some(c) = collider(a, id, angle)? {
                        self.colliders.push(c)
                    }
                    let (mass, visual) = if a.contains_key("mesh") {
                        self.mesh(a, angle, id, parent, pos, quat)?
                    } else {
                        solid(a, angle, id, parent, pos, quat)?
                    };
                    solids.push(mass);
                    self.visuals.push(visual);
                }
                "inertial" => {
                    if inert.is_some() {
                        return Err("duplicate inertial".into());
                    }
                    attrs(a, "pos quat euler axisangle zaxis mass diaginertia")?;
                    let Frame(ipos, iquat) = frame(a, angle)?;
                    let mass = num(a, "mass", -1.)?;
                    let inertia = arr(a, "diaginertia", [-1.; 3])?;
                    if mass <= 0.
                        || inertia
                            .iter()
                            .any(|&i| i <= 0. || i * 2. > inertia.iter().sum::<f64>() + 1e-14)
                    {
                        return Err("invalid body inertia".into());
                    }
                    inert = Some(
                        json!({"parent":parent,"pos":pos,"quat":quat,"ipos":ipos,"iquat":iquat,"mass":mass,"inertia":inertia,"invweight":0.}),
                    )
                }
                "joint" => {
                    if nested {
                        return Err("put joint elements before child bodies".into());
                    }
                    attrs(
                        a,
                        "name type pos axis ref springref stiffness damping armature range margin limited",
                    )?;
                    let kind = match get(a, "type", "hinge") {
                        "hinge" => 3,
                        "slide" => 2,
                        _ => return Err("expected hinge or slide".into()),
                    };
                    let scale = if kind == 3 { angle } else { 1. };
                    let limited = match get(a, "limited", "auto") {
                        "auto" => a.contains_key("range"),
                        "true" => true,
                        "false" => false,
                        _ => return Err("invalid limited".into()),
                    };
                    if limited {
                        let bounds = range(a, "range")?
                            .ok_or("missing joint range")?
                            .map(|x| x * scale);
                        self.rules.push(json!({"solref":[0.02,1.0],"solimp":[0.9,0.95,0.001,0.5,2.0],"kind":{"limit":{"joint":self.joints.len(),"weight":1.0,"margin":num(a,"margin",0.)?,"range":bounds}}}))
                    }
                    if let Some(name) = a.get("name") {
                        if self.ids.insert(name.clone(), self.joints.len()).is_some() {
                            return Err("duplicate joint".into());
                        }
                    }
                    let axis = unit(arr(a, "axis", [0., 0., 1.])?)?;
                    self.joints.push(json!({"body":id,"kind":kind,"axis":axis,"pos":arr(a,"pos",Z)?,"stiffness":num(a,"stiffness",0.)?}));
                    self.q.push(scale * num(a, "ref", 0.)?);
                    self.spring.push(scale * num(a, "springref", 0.)?);
                    self.damping.push(num(a, "damping", 0.)?);
                    self.arm.push(num(a, "armature", 0.)?);
                }
                _ => return Err(format!("unsupported Core 2 body element {}", child.tag)),
            }
        }
        if inert.is_none() && solids.len() == 1 {
            inert = solids.pop()
        }
        if inert.is_none() && !solids.is_empty() {
            inert = Some(combine(&solids)?)
        }
        self.bodies.push(inert.ok_or("body requires inertia")?);
        for child in &node.kids {
            if child.tag == "body" {
                self.body(child, id, angle)?
            }
        }
        Ok(())
    }
}
fn range(a: &Attr, key: &str) -> R<Option<[f64; 2]>> {
    if a.contains_key(key) {
        Ok(Some(arr(a, key, [0.; 2])?))
    } else {
        Ok(None)
    }
}
pub fn compile_core2(xml: &str) -> R<Value> {
    compile(xml, &|_| {
        Err("Core 2 inline XML cannot read external files".into())
    })
}
pub fn compile_core2_file(path: &Path) -> R<Value> {
    with_local_files(path, compile)
}
fn compile(xml: &str, read: &dyn Fn(&str) -> R<Vec<u8>>) -> R<Value> {
    let mut files = Files {
        read,
        seen: Set::new(),
        budget: 32 * 1024 * 1024,
        nodes: 0,
    };
    if xml.len() > 4 * 1024 * 1024 {
        return Err("MJCF exceeds 4 MiB".into());
    }
    let mut root = files.parse(xml.trim_start_matches(char::from_u32(0xfeff).unwrap()), 0)?;
    if root.tag != "mujoco" {
        return Err("expected mujoco".into());
    }
    attrs(&root.a, "model")?;
    let mut angle = std::f64::consts::PI / 180.;
    let mut dt = 0.002;
    let mut gravity = [0., 0., -9.81];
    let mut integrator = 0;
    let mut solver = "newton";
    let mut elliptic = false;
    let mut tree = Tree::default();
    prepare(&mut root, &mut files, &mut tree)?;
    let mut drives = vec![];
    let mut sensors = vec![];
    tree.home.push(Frame(Z, ID));
    tree.names.insert("world".into(), 0);
    tree.bodies.push(json!({"parent":0,"pos":Z,"quat":ID,"ipos":Z,"iquat":ID,"mass":0,"inertia":Z,"invweight":0}));
    for n in &root.kids {
        match n.tag.as_str() {
            "visual" | "statistic" | "size" | "default" | "asset" => (),
            "compiler" | "option" if !n.kids.is_empty() => {
                return Err("unsupported compiler or option child".into())
            }
            "compiler" => {
                attrs(&n.a, "angle meshdir texturedir assetdir autolimits")?;
                if get(&n.a, "autolimits", "true") != "true" {
                    return Err("manual autolimits unsupported".into());
                }
                angle = match get(&n.a, "angle", "degree") {
                    "degree" => std::f64::consts::PI / 180.,
                    "radian" => 1.,
                    _ => return Err("invalid angle".into()),
                }
            }
            "option" => {
                attrs(&n.a, "gravity timestep integrator solver cone jacobian")?;
                solver = match get(&n.a, "solver", "Newton") {
                    "Newton" => "newton",
                    "PGS" => "pgs",
                    "CG" => "cg",
                    _ => return Err("unsupported solver".into()),
                };
                elliptic = match get(&n.a, "cone", "pyramidal") {
                    "elliptic" => true,
                    "pyramidal" => false,
                    _ => return Err("unsupported cone".into()),
                };
                if !matches!(get(&n.a, "jacobian", "auto"), "auto" | "dense" | "sparse") {
                    return Err("invalid jacobian".into());
                }
                dt = num(&n.a, "timestep", dt)?;
                gravity = arr(&n.a, "gravity", gravity)?;
                integrator = match get(&n.a, "integrator", "Euler") {
                    "Euler" => 0,
                    "RK4" => 1,
                    "implicit" => 2,
                    "implicitfast" => 3,
                    _ => return Err("invalid integrator".into()),
                }
            }
            "worldbody" | "actuator" | "sensor" | "tendon" | "equality" => attrs(&n.a, "")?,
            _ => return Err(format!("unsupported Core 2 section {}", n.tag)),
        }
    }
    let mut remaining = 50000;
    for n in root.kids.iter_mut().filter(|n| n.tag == "worldbody") {
        n.kids = flatten(&n.kids, Frame(Z, ID), angle, "", &mut remaining)?;

        for child in &n.kids {
            match child.tag.as_str() {
                "site" => {
                    tree.site(&child.a, 0, angle)?;
                    continue;
                }
                "light" | "camera" => continue,
                _ => (),
            }
            if child.tag == "geom" && child.kids.is_empty() {
                attrs(
                    &child.a,
                    "name type pos quat axisangle euler zaxis size condim contype conaffinity rgba friction",
                )?;
                if let Some(c) = collider(&child.a, 0, angle)? {
                    tree.colliders.push(c)
                }
                continue;
            }
            if child.tag != "body" {
                return Err("expected body".into());
            }
            tree.body(child, 0, angle)?
        }
    }
    for section in root.kids.iter().filter(|x| x.tag == "equality") {
        for n in &section.kids {
            let a = &n.a;
            let body = |name: &str| tree.names.get(name).copied().ok_or("unknown equality body");
            let joint = |name: &str| tree.ids.get(name).copied().ok_or("unknown equality joint");
            let kind = match n.tag.as_str() {
                "joint" => {
                    attrs(a, "name joint1 joint2 polycoef solref solimp")?;
                    json!({"joint":{"a":joint(req(a,"joint1")?)?,"b":a.get("joint2").map(|s|joint(s)).transpose()?,"weight":1.,"poly":arr(a,"polycoef",[0.,1.,0.,0.,0.])?}})
                }
                "connect" | "weld" => {
                    let i = body(req(a, "body1")?)?;
                    let j = body(get(a, "body2", "world"))?;
                    let Frame(x, u) = tree.home[i];
                    let Frame(y, v) = tree.home[j];
                    let inv = |[w, x, y, z]: Q| [w, -x, -y, -z];
                    let anchor = arr(a, "anchor", Z)?;
                    if n.tag == "connect" {
                        attrs(a, "name body1 body2 anchor solref solimp")?;
                        req(a, "anchor")?;
                        json!({"connect":{"a":i,"b":j,"pa":anchor,"pb":rot(inv(v),sub(tree.home[i].point(anchor),y))}})
                    } else {
                        attrs(a, "name body1 body2 anchor solref solimp torquescale")?;
                        json!({"weld":{"a":i,"b":j,"pa":rot(inv(u),sub(tree.home[j].point(anchor),x)),"pb":anchor,"relative":mul(inv(u),v),"torque":num(a,"torquescale",1.)?,"spin_weight":0.}})
                    }
                }
                _ => return Err("unsupported equality".into()),
            };
            tree.rules.push(json!({"kind":kind,"solref":arr(a,"solref",[0.02,1.])?,"solimp":arr(a,"solimp",[0.9,0.95,0.001,0.5,2.])?}));
        }
    }
    if tree.q.is_empty() {
        return Err("missing scalar joints".into());
    }
    for n in root
        .kids
        .iter()
        .filter(|n| matches!(n.tag.as_str(), "actuator" | "sensor"))
    {
        for child in &n.kids {
            if !child.kids.is_empty() {
                return Err("unexpected child".into());
            }
            let a = &child.a;
            let crank = if a.contains_key("cranksite") {
                if a.contains_key("joint") || n.tag == "sensor" {
                    return Err("invalid slider crank".into());
                }
                Some(
                    json!({"crank":tree.sites.get(req(a,"cranksite")?).ok_or("unknown cranksite")?,"slider":tree.sites.get(req(a,"slidersite")?).ok_or("unknown slidersite")?,"rod":num(a,"cranklength",0.)?}),
                )
            } else {
                None
            };
            let joint = if crank.is_some() {
                0
            } else {
                *tree.ids.get(req(a, "joint")?).ok_or("unknown joint")?
            };
            if n.tag == "sensor" {
                attrs(a, "name joint")?;
                if !matches!(child.tag.as_str(), "jointpos" | "jointvel") {
                    return Err("unsupported joint sensor".into());
                }
                let offset = tree.joints[..joint]
                    .iter()
                    .filter(|j| j["kind"] == 0)
                    .count()
                    * if child.tag == "jointpos" { 6 } else { 5 };
                sensors.push((child.tag.clone(), joint + offset));
                continue;
            }
            let keys =
                "name joint gear ctrlrange forcerange ctrllimited cranksite slidersite cranklength";
            if !matches!(get(a, "ctrllimited", "auto"), "auto" | "true" | "false")
                || get(a, "ctrllimited", "auto") == "true" && !a.contains_key("ctrlrange")
            {
                return Err("invalid ctrllimited".into());
            }
            let (gain, bias) = match child.tag.as_str() {
                "motor" => {
                    attrs(a, keys)?;
                    (1., Z)
                }
                "position" => {
                    attrs(a, &format!("{keys} kp kv"))?;
                    let kp = num(a, "kp", 1.)?;
                    (kp, [0., -kp, -num(a, "kv", 0.)?])
                }
                "velocity" => {
                    attrs(a, &format!("{keys} kv"))?;
                    let kv = num(a, "kv", 1.)?;
                    (kv, [0., 0., -kv])
                }
                _ => return Err("unsupported actuator".into()),
            };
            drives.push(json!({"crank":crank,"joint":joint,"gear":num(a,"gear",1.)?,"gain":[gain,0.,0.],"bias":bias,"control":if get(a,"ctrllimited","auto")=="false"{None}else{range(a,"ctrlrange")?},"force":range(a,"forcerange")?}))
        }
    }
    Ok(
        json!({"model":{"solver":solver,"elliptic":elliptic,"home_weights":true,"rules":tree.rules,"pairs":tree.pairs()?,"tendons":tree.tendons(&root)?,"bodies":tree.bodies,"joints":tree.joints,"qpos0":tree.q,"spring":tree.spring,
 "armature":tree.arm,"damping":tree.damping,"gravity":gravity,"dt":dt,"integrator":integrator,"drives":drives},"sensors":sensors,"visuals":tree.visuals}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unknown_physics() {
        assert!(compile_core2("<mujoco><worldbody><body><joint/><inertial mass='1' pos='0 0 0' diaginertia='1 1 1'/><geom/></body></worldbody></mujoco>").is_err());
    }
}

// Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Modified Rust translation of mjCGeom::GetVolume and SetInertia (solid primitives).
fn solid(a: &Attr, angle: f64, id: usize, parent: usize, pos: V, quat: Q) -> R<(Value, Value)> {
    use std::f64::consts::PI;
    attrs(
        a,
        "name type size pos quat axisangle euler zaxis mass density rgba contype conaffinity condim friction",
    )?;
    let shape = get(a, "type", "sphere");
    let size = numbers(req(a, "size")?)?;
    if size.iter().any(|&x| x <= 0.) || a.contains_key("mass") && a.contains_key("density") {
        return Err("invalid size or mass definition".into());
    }
    let (volume, unit_inertia) = match (shape, size.as_slice()) {
        ("sphere", [r]) => (4. * PI * r * r * r / 3., [0.4 * r * r; 3]),
        ("box", [x, y, z]) => (
            8. * x * y * z,
            [
                (y * y + z * z) / 3.,
                (x * x + z * z) / 3.,
                (x * x + y * y) / 3.,
            ],
        ),
        ("ellipsoid", [x, y, z]) => (
            4. * PI * x * y * z / 3.,
            [
                (y * y + z * z) / 5.,
                (x * x + z * z) / 5.,
                (x * x + y * y) / 5.,
            ],
        ),
        ("capsule" | "cylinder", [r, h]) => {
            let height = 2. * h;
            let ball = if shape == "capsule" {
                4. * PI * r * r * r / 3.
            } else {
                0.
            };
            let volume = PI * r * r * height + ball;
            let s = ball / volume;
            let c = 1. - s;
            let i = c * (3. * r * r + height * height) / 12.
                + s * (0.4 * r * r + height * (3. * r + 2. * height) / 8.);
            (volume, [i, i, c * r * r * 0.5 + s * 0.4 * r * r])
        }
        _ => return Err("unsupported geom type or size".into()),
    };
    let Frame(ipos, iquat) = frame(a, angle)?;
    let mass = num(a, "mass", volume * num(a, "density", 1000.)?)?;
    if !mass.is_finite() || mass <= 0. {
        return Err("positive solid mass required".into());
    }
    let inertia = unit_inertia.map(|x| x * mass);
    let rgba = arr(a, "rgba", [0.62, 0.72, 0.8, 1.])?;
    Ok((
        json!({"parent":parent,"pos":pos,"quat":quat,"ipos":ipos,"iquat":iquat,"mass":mass,"inertia":inertia,"invweight":0.}),
        json!({"body":id,"kind":shape,"pos":ipos,"quat":iquat,"size":size,"rgba":rgba}),
    ))
}

struct Collider {
    body: usize,
    pos: V,
    normal: Option<V>,
    radius: f64,
    mask: u32,
    affinity: u32,
    dim: u32,
    shape: Value,
    orientation: Q,
    friction: f64,
}
fn collider(a: &Attr, body: usize, angle: f64) -> R<Option<Collider>> {
    let mask = get(a, "contype", "1")
        .parse::<u32>()
        .map_err(|_| "invalid contype")?;
    let affinity = get(a, "conaffinity", "1")
        .parse::<u32>()
        .map_err(|_| "invalid conaffinity")?;
    if mask == 0 && affinity == 0 {
        return Ok(None);
    }
    let Frame(pos, q) = frame(a, angle)?;
    let size = numbers(req(a, "size")?)?;
    let mut shape = Value::Null;
    let (radius, normal) = match (get(a, "type", "sphere"), &size[..]) {
        (kind @ ("capsule" | "cylinder"), [r, h]) if *r > 0. && *h > 0. => {
            shape = json!({(kind):{"half":h}});
            (*r, None)
        }
        ("box", [x, y, z]) if *x > 0. && *y > 0. && *z > 0. => {
            shape = json!({"box":{"extent":size}});
            (norm([*x, *y, *z]), None)
        }
        ("sphere", [r]) if *r > 0. => (*r, None),
        ("plane", [_, _, z]) if body == 0 && *z > 0. => (0., Some(rot(q, [0., 0., 1.]))),
        _ => {
            return Err("only sphere and world plane collisions are supported in packed XML".into())
        }
    };
    Ok(Some(Collider {
        body,
        pos,
        normal,
        radius,
        mask,
        affinity,
        shape,
        orientation: q,
        friction: *numbers(get(a, "friction", "1"))?
            .first()
            .ok_or("missing friction")?,
        dim: get(a, "condim", "3").parse().map_err(|_| "bad condim")?,
    }))
}
impl Tree {
    fn pairs(&self) -> R<Vec<Value>> {
        let mut weld = vec![0; self.bodies.len()];
        let mut parent = vec![0; weld.len()];
        for i in 1..weld.len() {
            let p = self.bodies[i]["parent"].as_u64().ok_or("body parent")? as usize;
            parent[i] = weld[p];
            weld[i] = if self.joints.iter().any(|j| j["body"] == i) {
                i
            } else {
                weld[p]
            };
        }
        if self.colliders.len() > 4096 {
            return Err("collision candidate capacity".into());
        }
        let mut pairs = vec![];
        for (i, x) in self.colliders.iter().enumerate() {
            for y in &self.colliders[..i] {
                let (a, b) = if x.normal.is_some() || y.normal.is_none() && x.shape.is_null() {
                    (x, y)
                } else {
                    (y, x)
                };
                let (u, v) = (weld[a.body], weld[b.body]);
                if u == v
                    || (u != 0 && v != 0 && (parent[u] == v || parent[v] == u))
                    || ((a.mask & b.affinity) | (b.mask & a.affinity)) == 0
                {
                    continue;
                }
                if !matches!(a.dim, 1 | 3) || !matches!(b.dim, 1 | 3) {
                    return Err("unsupported condim".into());
                }
                let friction = if a.dim.max(b.dim) == 3 {
                    Some(a.friction.max(b.friction).max(1e-5))
                } else {
                    None
                };
                let mut shape = b.shape.clone();
                if let (Some(e1), Some(e2)) = (a.shape.get("box"), b.shape.get("box")) {
                    shape = json!({"boxes":{"first":e1["extent"],"second":e2["extent"],"qa":a.orientation}});
                } else if a.normal.is_none()
                    && (!a.shape.is_null() || b.shape.get("cylinder").is_some())
                {
                    let enclosure = |x: &Collider| -> (f64, bool) {
                        if let Some(h) = x.shape["capsule"]["half"].as_f64() {
                            (h, true)
                        } else {
                            (
                                x.shape["cylinder"]["half"].as_f64().unwrap_or(0.),
                                x.shape.is_null(),
                            )
                        }
                    };
                    let (ha, ca) = enclosure(a);
                    let (hb, cb) = enclosure(b);
                    shape = json!({"segments":{"ha":ha,"hb":hb,"qa":a.orientation,"exact":ca&&cb}});
                }

                if pairs.len() >= 65536 {
                    return Err("too many Core 2 candidate pairs".into());
                }
                pairs.push(json!({"shape":shape,"orientation":b.orientation,"friction":friction,"a":a.body,"b":b.body,"pa":a.pos,"pb":b.pos,"normal":a.normal,"ra":a.radius,"rb":b.radius,
 "impratio":1.0,"solref":[0.02,1.0],"solimp":[0.9,0.95,0.001,0.5,2.0]}))
            }
        }
        Ok(pairs)
    }
    fn tendons(&self, root: &Node) -> R<Vec<Value>> {
        let mut list = vec![];
        for node in root.kids.iter().filter(|n| n.tag == "tendon") {
            for t in &node.kids {
                if t.tag != "fixed" || t.kids.is_empty() {
                    return Err("expected fixed tendon with joint coefficients".into());
                }
                attrs(&t.a, "name stiffness damping springlength")?;
                let mut c = vec![0.; self.q.len()];
                for j in &t.kids {
                    if j.tag != "joint" || !j.kids.is_empty() {
                        return Err("expected tendon joint".into());
                    }
                    attrs(&j.a, "joint coef")?;
                    let i = *self
                        .ids
                        .get(req(&j.a, "joint")?)
                        .ok_or("unknown tendon joint")?;
                    c[i] += num(&j.a, "coef", 1.)?;
                }
                let x = c.iter().zip(&self.q).map(|(a, b)| a * b).sum::<f64>();
                let range = if let Some(s) = t.a.get("springlength") {
                    match numbers(s)?.as_slice() {
                        [a] if *a == -1. => [x, x],
                        [a] => [*a, *a],
                        [a, b] => [*a, *b],
                        _ => return Err("invalid tendon range".into()),
                    }
                } else {
                    [x, x]
                };
                list.push(json!({"coef":c,"range":range,"k":num(&t.a,"stiffness",0.)?,"d":num(&t.a,"damping",0.)?}))
            }
        }
        Ok(list)
    }
}

// Resolve includes before defaults as in xml_native_reader.cc. Keep the
// untrusted inline reader isolated from the file-backed CLI.
fn prepare(root: &mut Node, files: &mut Files<'_>, tree: &mut Tree) -> R<()> {
    let mut c = Compiler::default();
    let mut dir = "";
    for n in &root.kids {
        match n.tag.as_str() {
            "default" => c.defaults(n, Map::new(), true)?,
            "compiler" => dir = get(&n.a, "meshdir", get(&n.a, "assetdir", "")),
            _ => (),
        }
    }
    c.classes.entry("main".into()).or_default();
    for section in root.kids.iter().filter(|n| n.tag == "asset") {
        for n in &section.kids {
            let a = c.resolve(n, "main")?;
            match n.tag.as_str() {
                "mesh" => {
                    let (key, v) = mesh_asset(&a, files, dir)?;
                    if tree.meshes.insert(key, v).is_some() {
                        return Err("duplicate mesh".into());
                    }
                }
                "material" | "texture" => (),
                _ => return Err(format!("unsupported asset {}", n.tag)),
            }
        }
    }
    fn expand(n: &mut Node, c: &Compiler, base: &str) -> R<()> {
        let next = n.a.remove("childclass").unwrap_or_else(|| base.into());
        if !c.classes.contains_key(&next) {
            return Err("unknown childclass".into());
        }
        for k in &mut n.kids {
            if matches!(k.tag.as_str(), "body" | "replicate" | "frame") {
                expand(k, c, &next)?;
                continue;
            }
            if k.tag == "freejoint" {
                continue;
            }
            k.a = c.resolve(k, &next)?;
            k.a.remove("class");
            if k.tag == "geom" {
                k.a.remove("material");
                k.a.remove("group");
                if k.a.contains_key("fromto") {
                    if !matches!(get(&k.a, "type", "sphere"), "capsule" | "cylinder") {
                        return Err("unsupported fromto".into());
                    }
                    let [x, y, z, u, v, w] = arr(&k.a, "fromto", [0.; 6])?;
                    let d = sub([x, y, z], [u, v, w]);
                    let mid = add([u, v, w], d.map(|x| x * 0.5));
                    let r = *numbers(req(&k.a, "size")?)?
                        .first()
                        .ok_or("missing radius")?;
                    k.a.remove("fromto");
                    for a in ["quat", "axisangle", "euler"] {
                        k.a.remove(a);
                    }
                    k.a.insert("size".into(), format!("{} {}", r, norm(d) * 0.5));
                    for (key, v) in [("pos", mid), ("zaxis", d)] {
                        k.a.insert(key.into(), format!("{} {} {}", v[0], v[1], v[2]));
                    }
                }
            }
        }
        Ok(())
    }
    for n in &mut root.kids {
        if matches!(
            n.tag.as_str(),
            "worldbody" | "actuator" | "sensor" | "tendon"
        ) {
            expand(n, &c, "main")?
        }
    }
    Ok(())
}
impl Tree {
    fn site(&mut self, a: &Attr, body: usize, angle: f64) -> R<()> {
        attrs(
            a,
            "name pos quat euler axisangle zaxis size type material group rgba",
        )?;
        let Frame(pos, q) = frame(a, angle)?;
        if let Some(name) = a.get("name") {
            if self
                .sites
                .insert(
                    name.clone(),
                    json!({"body":body,"pos":pos,"axis":rot(q,[0.,0.,1.])}),
                )
                .is_some()
            {
                return Err("duplicate site".into());
            }
        }
        Ok(())
    }
}
// mjCBody::InertiaFromGeom. Rotate and shift each inertia to the combined
// center of mass, then diagonalize the symmetric tensor by Jacobi rotations.
// Modified Rust translation of mjuu_eig3 (user/user_util.cc).
fn principal(m: [V; 3]) -> R<(V, Q)> {
    const EPS: f64 = 1e-12;
    let mut q = ID;
    let mut values = Z;
    for _ in 0..500 {
        let axes = [
            rot(q, [1., 0., 0.]),
            rot(q, [0., 1., 0.]),
            rot(q, [0., 0., 1.]),
        ];
        let mut d = [Z; 3];
        for i in 0..3 {
            let tmp: V = std::array::from_fn(|j| {
                axes[i][0] * m[0][j] + axes[i][1] * m[1][j] + axes[i][2] * m[2][j]
            });
            for j in 0..3 {
                d[i][j] = tmp[0] * axes[j][0] + tmp[1] * axes[j][1] + tmp[2] * axes[j][2]
            }
            values[i] = d[i][i];
        }
        let (i, j, k) = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]
            .into_iter()
            .max_by(|a, b| d[a.0][a.1].abs().total_cmp(&d[b.0][b.1].abs()))
            .unwrap();
        if d[i][j].abs() < EPS {
            break;
        }
        let tau = (values[j] - values[i]) / (2. * d[i][j]);
        let t = 1. / (tau.abs() + (1. + tau * tau).sqrt());
        let c = 1. / (1. + t * t).sqrt();
        if c > 1. - EPS {
            break;
        }
        let mut u = [0.; 4];
        u[k + 1] = (0.5 - 0.5 * c).sqrt() * if (tau >= 0.) != (k == 1) { -1. } else { 1. };
        u[0] = (1. - u[k + 1] * u[k + 1]).sqrt();
        q = unit(mul(q, unit(u)?))?;
    }
    for j in [0, 1, 0] {
        if values[j] + EPS < values[j + 1] {
            values.swap(j, j + 1);
            let mut u = [0.; 4];
            u[0] = std::f64::consts::FRAC_1_SQRT_2;
            u[(j + 2) % 3 + 1] = u[0];
            q = unit(mul(q, u))?;
        }
    }
    Ok((values, q))
}
fn combine(v: &[Value]) -> R<Value> {
    let mut parts = vec![];
    for x in v {
        let parse = |k: &str| serde_json::from_value::<V>(x[k].clone()).map_err(|e| e.to_string());
        parts.push((
            x["mass"].as_f64().ok_or("invalid mass")?,
            parse("ipos")?,
            diag(parse("inertia")?),
            serde_json::from_value(x["iquat"].clone()).map_err(|e| e.to_string())?,
        ));
    }
    let (mass, center, t) = mass::weld(parts)?;
    let (i, q) = principal(t)?;
    let mut b = v[0].clone();
    b["mass"] = json!(mass);
    b["ipos"] = json!(center);
    b["iquat"] = json!(q);
    b["inertia"] = json!(i);
    Ok(b)
}

// xml_native_reader.cc mjXReader::Body: orientation is recomputed from
// i*euler, whereas the translation accumulates in the preceding frame.
fn frame_product(base: Frame, local: Frame) -> Frame {
    let Frame(p, [w, x, y, z]) = base;
    let Frame([a, b, c], q) = local;
    let v = [
        (w * w + x * x - y * y - z * z) * a + 2. * (x * y - w * z) * b + 2. * (x * z + w * y) * c,
        2. * (x * y + w * z) * a + (w * w - x * x + y * y - z * z) * b + 2. * (y * z - w * x) * c,
        2. * (x * z - w * y) * a + 2. * (y * z + w * x) * b + (w * w - x * x - y * y + z * z) * c,
    ];
    Frame(add(p, v), mul(base.1, q))
}
fn flatten(
    nodes: &[Node],
    base: Frame,
    angle: f64,
    suffix: &str,
    left: &mut usize,
) -> R<Vec<Node>> {
    let mut out = vec![];
    for n in nodes {
        *left = left.checked_sub(1).ok_or("expanded MJCF node limit")?;
        if n.tag == "frame" {
            attrs(&n.a, "name pos euler quat axisangle zaxis")?;
            out.extend(flatten(
                &n.kids,
                frame_product(base, frame(&n.a, angle)?),
                angle,
                suffix,
                left,
            )?);
            continue;
        }
        if n.tag == "replicate" {
            attrs(&n.a, "count sep euler offset")?;
            let count = req(&n.a, "count")?
                .parse::<usize>()
                .map_err(|_| "invalid replication count")?;
            if count == 0 || count > *left || n.kids.is_empty() {
                return Err("invalid or excessive replication".into());
            }
            let width = count.to_string().len();
            let offset = arr(&n.a, "offset", Z)?;
            let euler = arr(&n.a, "euler", Z)?;
            let mut pos = Z;
            for i in 0..count {
                let mut q = ID;
                for (k, t) in euler.iter().enumerate() {
                    let a = t * (i as f64);
                    let r = if angle == 1. {
                        a
                    } else {
                        a / 180. * std::f64::consts::PI
                    };
                    let (s, c) = (r * 0.5).sin_cos();
                    let mut u = [c, 0., 0., 0.];
                    u[k + 1] = s;
                    q = mul(q, u);
                }
                let tail = format!("{}{i:0width$}{suffix}", get(&n.a, "sep", ""));
                out.extend(flatten(
                    &n.kids,
                    frame_product(base, Frame(pos, q)),
                    angle,
                    &tail,
                    left,
                )?);
                pos = frame_product(Frame(pos, q), Frame(offset, ID)).0;
            }
            continue;
        }
        let mut item = Node {
            tag: n.tag.clone(),
            a: n.a.clone(),
            kids: vec![],
        };
        if let Some(name) = item.a.get_mut("name") {
            name.push_str(suffix)
        }
        if base.0 != Z || base.1 != ID {
            if !matches!(
                n.tag.as_str(),
                "body" | "geom" | "site" | "camera" | "light"
            ) {
                return Err("unsupported framed element".into());
            }
            let Frame(pos, q) = frame_product(base, frame(&n.a, angle)?);
            for k in ["euler", "axisangle", "zaxis"] {
                item.a.remove(k);
            }
            item.a
                .insert("pos".into(), format!("{} {} {}", pos[0], pos[1], pos[2]));
            item.a.insert(
                "quat".into(),
                format!("{} {} {} {}", q[0], q[1], q[2], q[3]),
            );
        }
        item.kids = flatten(&n.kids, Frame(Z, ID), angle, suffix, left)?;
        out.push(item);
    }
    Ok(out)
}
impl Tree {
    fn mesh(
        &self,
        a: &Attr,
        angle: f64,
        id: usize,
        parent: usize,
        pos: V,
        quat: Q,
    ) -> R<(Value, Value)> {
        attrs(a,"name mesh type pos quat axisangle euler zaxis mass density rgba contype conaffinity condim")?;
        if get(a, "type", "mesh") != "mesh" {
            return Err("unsupported fitted mesh primitive".into());
        }
        let mut shape = self
            .meshes
            .get(req(a, "mesh")?)
            .ok_or("unknown mesh")?
            .clone();
        shape["density"] = json!(num(a, "density", 1000.)?);
        let (m, c, t) = mass::compound(std::slice::from_ref(&shape))?;
        let (d, q) = principal(t)?;
        let f = frame(a, angle)?;
        let mass = num(a, "mass", m)?;
        let inertia = d.map(|x| x * mass / m);
        shape["pos"] = json!(f.0);
        shape["quat"] = json!(f.1);
        shape["body"] = json!(id);
        Ok((
            json!({"parent":parent,"pos":pos,"quat":quat,"mass":mass,"ipos":f.point(c),"iquat":mul(f.1,q),"inertia":inertia,"invweight":0.}),
            shape,
        ))
    }
}
