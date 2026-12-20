//! Strict standalone MJCF reader for explicit-inertia articulated models.
//! Reuses the existing bounded XML parser. Unknown physics is rejected.
use super::*;
#[derive(Default)]
struct Tree {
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
        let mut inert = None;
        let mut solids = vec![];
        let mut nested = false;
        for child in &node.kids {
            let a = &child.a;
            if child.tag != "body" && !child.kids.is_empty() {
                return Err("unexpected nested MJCF element".into());
            }
            match child.tag.as_str() {
                "body" => nested = true,
                "geom" => {
                    if let Some(c) = collider(a, id, angle)? {
                        self.colliders.push(c)
                    }
                    let (mass, visual) = solid(a, angle, id, parent, pos, quat)?;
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
                        self.rules.push(json!({"solref":[0.02,1.0],"solimp":[0.9,0.95,0.001,0.5,2.0],"kind":{"limit":{"joint":self.q.len(),"weight":1.0,"margin":num(a,"margin",0.)?,"range":bounds}}}))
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
        self.bodies
            .push(inert.ok_or("need explicit inertia or one solid geom per body")?);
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
    let mut files = Files {
        read: &|_| Err("Core 2 inline XML cannot read external files".into()),
        seen: Set::new(),
        budget: 4 * 1024 * 1024,
        nodes: 0,
    };
    if xml.len() > 4 * 1024 * 1024 {
        return Err("MJCF exceeds 4 MiB".into());
    }
    let root = files.parse(xml, 0)?;
    if root.tag != "mujoco" {
        return Err("expected mujoco".into());
    }
    attrs(&root.a, "model")?;
    let mut angle = std::f64::consts::PI / 180.;
    let mut dt = 0.002;
    let mut gravity = [0., 0., -9.81];
    let mut integrator = 0;
    let mut tree = Tree::default();
    let mut drives = vec![];
    let mut sensors = vec![];
    tree.bodies.push(json!({"parent":0,"pos":Z,"quat":ID,"ipos":Z,"iquat":ID,"mass":0,"inertia":Z,"invweight":0}));
    for n in &root.kids {
        match n.tag.as_str() {
            "compiler" | "option" if !n.kids.is_empty() => {
                return Err("unsupported compiler or option child".into())
            }
            "compiler" => {
                attrs(&n.a, "angle")?;
                angle = match get(&n.a, "angle", "degree") {
                    "degree" => std::f64::consts::PI / 180.,
                    "radian" => 1.,
                    _ => return Err("invalid angle".into()),
                }
            }
            "option" => {
                attrs(&n.a, "gravity timestep integrator")?;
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
            "worldbody" | "actuator" | "sensor" | "tendon" => attrs(&n.a, "")?,
            _ => return Err(format!("unsupported Core 2 section {}", n.tag)),
        }
    }
    for n in root.kids.iter().filter(|n| n.tag == "worldbody") {
        for child in &n.kids {
            if child.tag == "geom" && child.kids.is_empty() {
                attrs(
                    &child.a,
                    "name type pos quat axisangle euler zaxis size condim contype conaffinity rgba",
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
            let joint = *tree.ids.get(req(a, "joint")?).ok_or("unknown joint")?;
            if n.tag == "sensor" {
                attrs(a, "name joint")?;
                if !matches!(child.tag.as_str(), "jointpos" | "jointvel") {
                    return Err("unsupported joint sensor".into());
                }
                sensors.push((child.tag.clone(), joint));
                continue;
            }
            let keys = "name joint gear ctrlrange forcerange";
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
            drives.push(json!({"joint":joint,"gear":num(a,"gear",1.)?,"gain":[gain,0.,0.],"bias":bias,"control":range(a,"ctrlrange")?,"force":range(a,"forcerange")?}))
        }
    }
    Ok(
        json!({"model":{"home_weights":true,"rules":tree.rules,"pairs":tree.pairs()?,"tendons":tree.tendons(&root)?,"bodies":tree.bodies,"joints":tree.joints,"qpos0":tree.q,"spring":tree.spring,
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
        "name type size pos quat axisangle euler zaxis mass density rgba contype conaffinity condim",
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
    let (radius, normal) = match (get(a, "type", "sphere"), &size[..]) {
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
        let mut pairs = vec![];
        for (i, x) in self.colliders.iter().enumerate() {
            for y in &self.colliders[..i] {
                let (a, b) = if x.normal.is_some() { (x, y) } else { (y, x) };
                let (u, v) = (weld[a.body], weld[b.body]);
                if u == v
                    || (u != 0 && v != 0 && (parent[u] == v || parent[v] == u))
                    || ((a.mask & b.affinity) | (b.mask & a.affinity)) == 0
                {
                    continue;
                }
                if a.dim != 1 || b.dim != 1 {
                    return Err("Core 2 packed collision requires condim=1".into());
                }
                if pairs.len() >= 1024 {
                    return Err("too many Core 2 candidate pairs".into());
                }
                pairs.push(json!({"a":a.body,"b":b.body,"pa":a.pos,"pb":b.pos,"normal":a.normal,"ra":a.radius,"rb":b.radius,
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
