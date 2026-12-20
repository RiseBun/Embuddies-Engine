//! Strict standalone MJCF reader for explicit-inertia articulated models.
//! Reuses the existing bounded XML parser. Unknown physics is rejected.
use super::*;
#[derive(Default)]
struct Tree {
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
        let mut nested = false;
        for child in &node.kids {
            let a = &child.a;
            if child.tag != "body" && !child.kids.is_empty() {
                return Err("unexpected nested MJCF element".into());
            }
            match child.tag.as_str() {
                "body" => nested = true,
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
                        "name type pos axis ref springref stiffness damping armature",
                    )?;
                    let kind = match get(a, "type", "hinge") {
                        "hinge" => 3,
                        "slide" => 2,
                        _ => return Err("expected hinge or slide".into()),
                    };
                    let scale = if kind == 3 { angle } else { 1. };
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
        self.bodies.push(inert.ok_or("explicit inertial required")?);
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
            "worldbody" | "actuator" | "sensor" => attrs(&n.a, "")?,
            _ => return Err(format!("unsupported Core 2 section {}", n.tag)),
        }
    }
    for n in root.kids.iter().filter(|n| n.tag == "worldbody") {
        for child in &n.kids {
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
        json!({"model":{"bodies":tree.bodies,"joints":tree.joints,"qpos0":tree.q,"spring":tree.spring,
 "armature":tree.arm,"damping":tree.damping,"gravity":gravity,"dt":dt,"integrator":integrator,"drives":drives},"sensors":sensors}),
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
