//! Fixed-base URDF -> validated native scene. No ROS installation or external simulator.
use emb_geometry::{asset, mass};
use roxmltree::Node;
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};
type N<'a> = Node<'a, 'a>;
type R<T> = Result<T, String>;
type V = [f64; 3];
type Q = [f64; 4];
const ID: Q = [1., 0., 0., 0.];
const ROOT: Frame = Frame([0.; 3], ID);
fn one<'a>(n: N<'a>, tag: &str) -> R<Option<N<'a>>> {
    let mut it = n.children().filter(|x| x.has_tag_name(tag));
    let first = it.next();
    if it.next().is_some() {
        return Err(format!("duplicate {tag}"));
    }
    Ok(first)
}
fn need<'a>(n: N<'a>, tag: &str) -> R<N<'a>> {
    one(n, tag)?.ok_or_else(|| format!("missing {tag}"))
}
fn attr<'a>(n: N<'a>, k: &str) -> R<&'a str> {
    n.attribute(k)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("missing {} {k}", n.tag_name().name()))
}
fn number(s: &str) -> R<f64> {
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("invalid number {s}"))
}
fn num(n: N, k: &str) -> R<f64> {
    number(attr(n, k)?)
}
fn vector(s: &str) -> R<V> {
    s.split_whitespace()
        .map(number)
        .collect::<R<Vec<_>>>()?
        .try_into()
        .map_err(|_| "expected three components".into())
}
fn mul([a, b, c, d]: Q, [w, x, y, z]: Q) -> Q {
    [
        a * w - b * x - c * y - d * z,
        a * x + b * w + c * z - d * y,
        a * y - b * z + c * w + d * x,
        a * z + b * y - c * x + d * w,
    ]
}
#[derive(Clone, Copy)]
struct Frame(V, Q);
impl Frame {
    fn at(self, n: N) -> R<Self> {
        let Some(o) = one(n, "origin")? else {
            return Ok(self);
        };
        let [x, y, z] = vector(o.attribute("xyz").unwrap_or("0 0 0"))?;
        let [a, b, c, d] = self.1;
        let p = mul(mul(self.1, [0., x, y, z]), [a, -b, -c, -d]);
        let [(sr, cr), (sp, cp), (sy, cy)] =
            vector(o.attribute("rpy").unwrap_or("0 0 0"))?.map(|x| (x * 0.5).sin_cos());
        let q = mul(mul([cy, 0., 0., sy], [cp, 0., sp, 0.]), [cr, sr, 0., 0.]);
        Ok(Frame(
            std::array::from_fn(|i| self.0[i] + p[i + 1]),
            mul(self.1, q),
        ))
    }
}
fn geometry(c: N, resolve: &mut dyn FnMut(&str) -> R<Vec<u8>>) -> R<Value> {
    let g = need(c, "geometry")?;
    let mut shapes = g.children().filter(|n| n.is_element());
    let n = shapes.next().ok_or("empty collision geometry")?;
    if shapes.next().is_some() {
        return Err("multiple shapes per collision".into());
    }
    Ok(match n.tag_name().name() {
        "box" => json!({"kind":"box","size":vector(attr(n,"size")?)?}),
        "sphere" => json!({"kind":"sphere","radius":num(n,"radius")?}),
        "cylinder" => {
            json!({"kind":"cylinder","height":num(n,"length")?,"radius":num(n,"radius")?})
        }
        "mesh" => {
            let file = attr(n, "filename")?;
            if file.contains(':') || Path::new(file).is_absolute() {
                return Err("expected relative local mesh path".into());
            }
            let fmt = Path::new(file)
                .extension()
                .and_then(|e| e.to_str())
                .ok_or("mesh extension")?
                .to_ascii_lowercase();
            let data = resolve(file)?;
            if c.has_tag_name("visual") {
                let (vertices, faces) = asset::visual(
                    &data,
                    &fmt,
                    vector(n.attribute("scale").unwrap_or("1 1 1"))?,
                    ID,
                    [0.; 3],
                )?;
                return Ok(json!({"kind":"surface","vertices":vertices,"faces":faces}));
            }
            let (vertices, faces) = asset::decode(
                &data,
                &fmt,
                vector(n.attribute("scale").unwrap_or("1 1 1"))?,
                false,
                None,
            )?;
            json!({"kind":"mesh","vertices":vertices,"faces":faces})
        }
        k => return Err(format!("unsupported collision {k}")),
    })
}
type Piece = (f64, V, [V; 3], Q);
fn inertia(i: N, f: Frame) -> R<Piece> {
    let Frame(p, q) = f.at(i)?;
    let t = need(i, "inertia")?;
    let [x, y, z, a, b, c] = ["ixx", "iyy", "izz", "ixy", "ixz", "iyz"].map(|k| num(t, k));
    let (a, b, c) = (a?, b?, c?);
    Ok((
        num(need(i, "mass")?, "value")?,
        p,
        [[x?, a, b], [a, y?, c], [b, c, z?]],
        q,
    ))
}
fn drive(n: N) -> R<Value> {
    let kind = match attr(n, "type")? {
        "revolute" => "hinge",
        "prismatic" => "slide",
        other => return Err(format!("unsupported joint {other}")),
    };
    if one(n, "mimic")?.is_some() {
        return Err("mimic requires explicit coupling".into());
    }
    let mut axis = match one(n, "axis")? {
        Some(x) => vector(attr(x, "xyz")?)?,
        None => [1., 0., 0.],
    };
    let norm = axis[0].hypot(axis[1]).hypot(axis[2]);
    if norm == 0. || !norm.is_finite() {
        return Err("invalid axis".into());
    }
    axis = axis.map(|x| x / norm);
    let limits = need(n, "limit")?;
    let (lo, hi) = (num(limits, "lower")?, num(limits, "upper")?);
    if lo >= hi {
        return Err("invalid limits".into());
    }
    let damping = if let Some(d) = one(n, "dynamics")? {
        if number(d.attribute("friction").unwrap_or("0"))? != 0. {
            return Err("unsupported dry joint friction".into());
        }
        number(d.attribute("damping").unwrap_or("0"))?
    } else {
        0.
    };
    let mut j = json!({"type":kind,"range":[lo,hi],"home":0_f64.clamp(lo,hi),"axis":axis,
 "kp":if kind=="hinge"{10.0}else{100.0},"kd":if kind=="hinge"{0.5}else{2.0},"damping":damping,"effort":num(limits,"effort")?});
    if let Some(v) = limits.attribute("velocity") {
        let x = number(v)?;
        if x <= 0. {
            return Err("invalid velocity".into());
        }
        j["urdf_velocity"] = json!(x);
    }
    Ok(j)
}
fn color(m: N) -> R<[f64; 4]> {
    let rgba: [f64; 4] = attr(need(m, "color")?, "rgba")?
        .split_whitespace()
        .map(number)
        .collect::<R<Vec<_>>>()?
        .try_into()
        .map_err(|_| "expected four rgba components")?;
    if rgba.iter().any(|x| !(0.0..=1.).contains(x)) {
        return Err("rgba outside [0,1]".into());
    }
    Ok(rgba)
}
pub fn load(file: &Path) -> R<String> {
    load_options(file, true)
}
pub fn load_options(file: &Path, include_visuals: bool) -> R<String> {
    let file = file.canonicalize().map_err(|e| e.to_string())?;
    let dir = file.parent().ok_or("missing robot directory")?;
    let xml = std::fs::read_to_string(&file).map_err(|e| e.to_string())?;
    parse(&xml, include_visuals, |file| {
        let path = dir
            .join(file)
            .canonicalize()
            .map_err(|e| format!("{file}: {e}"))?;
        if !path.starts_with(dir) || !path.is_file() {
            return Err("mesh outside robot directory".into());
        }
        std::fs::read(path).map_err(|e| e.to_string())
    })
}

/// Studio accepts only explicitly supplied buffers. No file lookup or URL
/// resolution is performed, even when the XML originated on this machine.
pub fn from_upload(xml: &str, files: &HashMap<String, &[u8]>) -> R<String> {
    let mut budget = 16 * 1024 * 1024usize;
    let mut names = HashMap::new();
    parse(xml, true, |file| {
        if file.contains('\\') || file.split('/').any(|p| p == ".." || p.is_empty()) {
            return Err("expected a relative mesh name without parent traversal".into());
        }
        let name = file.rsplit('/').next().ok_or("missing mesh name")?;
        let key = file.trim_start_matches("./").to_owned();
        if names
            .insert(name.to_owned(), key.clone())
            .is_some_and(|old| old != key)
        {
            return Err(format!("ambiguous mesh name: {name}"));
        }
        let bytes = files
            .get(name)
            .ok_or_else(|| format!("missing selected mesh: {name}"))?;
        budget = budget
            .checked_sub(bytes.len())
            .ok_or("expanded mesh input exceeds 16 MiB")?;
        Ok(bytes.to_vec())
    })
}
fn parse(
    xml: &str,
    include_visuals: bool,
    mut resolve: impl FnMut(&str) -> R<Vec<u8>>,
) -> R<String> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| e.to_string())?;
    let robot = doc.root_element();
    if !robot.has_tag_name("robot") {
        return Err("expected URDF robot".into());
    }
    let mut palette = HashMap::new();
    for m in robot
        .children()
        .filter(|n| include_visuals && n.has_tag_name("material"))
    {
        if palette.insert(attr(m, "name")?, color(m)?).is_some() {
            return Err("duplicate material".into());
        }
    }
    let mut links = HashMap::new();
    for node in robot.children().filter(|x| x.has_tag_name("link")) {
        if links.insert(attr(node, "name")?, node).is_some() {
            return Err("duplicate link".into());
        }
    }
    let mut children = HashMap::<_, Vec<_>>::new();
    let mut parents = HashSet::new();
    let mut names = HashSet::new();
    for j in robot.children().filter(|x| x.has_tag_name("joint")) {
        let parent = attr(need(j, "parent")?, "link")?;
        let child = attr(need(j, "child")?, "link")?;
        if !links.contains_key(parent)
            || !links.contains_key(child)
            || !parents.insert(child)
            || !names.insert(attr(j, "name")?)
        {
            return Err("unknown link, duplicate parent or duplicate joint".into());
        }
        children.entry(parent).or_default().push((child, j));
    }
    let mut roots = links.keys().copied().filter(|x| !parents.contains(x));
    let root = roots.next().ok_or("missing root or cyclic robot")?;
    if roots.next().is_some() {
        return Err("multiple roots".into());
    }
    let mut bodies = vec![json!({"id":root,"parts":[]})];
    let mut tensors: Vec<Vec<Piece>> = vec![vec![]];
    let mut stack = vec![(root, 0, ROOT, None::<N>)];
    let mut joints = vec![];
    let mut goal = vec![];
    let mut owners = json!({});
    while let Some((name, owner, pose, incoming)) = stack.pop() {
        let (idx, f) = if let Some(j) = incoming {
            let index = bodies.len();
            bodies.push(json!({
                "id":name, "parent":bodies[owner]["id"], "pos":pose.0, "quat":pose.1,
                "joint":drive(j)?, "parts":[], "urdf_joint":attr(j,"name")?
            }));
            tensors.push(vec![]);
            (index, ROOT)
        } else {
            (owner, pose)
        };
        let link = links.remove(name).ok_or("repeated link")?;
        owners[name] = bodies[idx]["id"].clone();
        let parts = bodies[idx]["parts"].as_array_mut().unwrap();
        let start = parts.len();
        for (k, c) in link
            .children()
            .filter(|x| x.has_tag_name("collision"))
            .enumerate()
        {
            let mut part = geometry(c, &mut resolve).map_err(|e| format!("{name}: {e}"))?;
            let Frame(pos, q) = f.at(c)?;
            part["id"] = json!(format!("{name}_g{k}"));
            part["pos"] = json!(pos);
            part["quat"] = json!(q);
            parts.push(part);
        }
        if idx != 0 {
            if let Some(i) = one(link, "inertial")? {
                tensors[idx].push(inertia(i, f)?)
            } else if parts.len() > start {
                let (m, p, t) = mass::compound(&parts[start..])?;
                tensors[idx].push((m, p, t, ID));
            }
        }
        let replaces: Vec<_> = parts[start..].iter().map(|x| x["id"].clone()).collect();
        for (k, v) in link
            .children()
            .filter(|x| include_visuals && x.has_tag_name("visual"))
            .enumerate()
        {
            let mut shape =
                geometry(v, &mut resolve).map_err(|e| format!("{name} visual {k}: {e}"))?;
            let Frame(pos, q) = f.at(v)?;
            let rgba = match one(v, "material")? {
                None => [0.65, 0.68, 0.72, 1.],
                Some(m) if one(m, "color")?.is_some() => color(m)?,
                Some(m) => *palette
                    .get(attr(m, "name")?)
                    .ok_or("unknown visual material")?,
            };
            shape["id"] = json!(v
                .attribute("name")
                .map(str::to_owned)
                .unwrap_or_else(|| format!("{name}_v{k}")));
            shape["pos"] = json!(pos);
            shape["quat"] = json!(q);
            shape["rgba"] = json!(rgba);
            shape["finish"] = json!("coat");
            shape["replaces"] = json!(replaces);
            let body = &mut bodies[idx];
            if body.get("visuals").is_none() {
                body["visuals"] = json!([]);
            }
            body["visuals"].as_array_mut().unwrap().push(shape);
        }
        // Depth first in document order. Welded frames inherit the owner's pose.
        for &(child, j) in children.get(name).into_iter().flatten().rev() {
            let moving = attr(j, "type")? != "fixed";
            stack.push((child, idx, f.at(j)?, moving.then_some(j)));
        }
    }
    if !links.is_empty() {
        return Err("disconnected cycle".into());
    }
    for (b, pieces) in bodies.iter_mut().zip(tensors).skip(1) {
        let (m, p, t) = mass::weld(pieces).map_err(|e| format!("{}: {e}", b["id"]))?;
        b["inertial"] = json!({"mass":m,"com":p,"tensor":t});
        joints.push(b["urdf_joint"].clone());
        goal.push(b["joint"]["home"].clone());
    }
    if joints.is_empty() {
        return Err("expected at least one drive".into());
    }
    let scene = json!({"bodies":bodies,"urdf":{"name":attr(robot,"name")?,"joints":joints,"owners":owners},
  "task":{"goal":goal,"horizon":40,"tolerance":0.1}});
    let raw = serde_json::to_string_pretty(&scene).map_err(|e| e.to_string())?;
    let checked = crate::scene::compile(raw.as_bytes())?;
    crate::visual::compile(&scene, &checked.joints, &checked.labels)?;
    Ok(raw)
}

/// Rewrite non-identity inertial frames as full tensors in the link basis.
/// Preserve COM, units and all non-inertial XML including visual assets.
pub fn link_frame_xml(file: &Path) -> R<String> {
    let xml = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
    let doc = roxmltree::Document::parse(&xml).map_err(|e| e.to_string())?;
    let robot = doc.root_element();
    if !robot.has_tag_name("robot") {
        return Err("expected URDF robot".into());
    }
    let mut edits = Vec::new();
    for link in robot.children().filter(|c| c.has_tag_name("link")) {
        let Some(i) = one(link, "inertial")? else {
            continue;
        };
        let Some(o) = one(i, "origin")? else { continue };
        let Some(rpy) = o.attribute_node("rpy") else {
            continue;
        };
        if vector(rpy.value())? == [0.; 3] {
            continue;
        }
        let (_, _, t) = mass::weld(vec![inertia(i, ROOT)?])?;
        edits.push((rpy.range_value(), "0 0 0".to_owned()));
        let tensor = need(i, "inertia")?;
        for (k, row, col) in [
            ("ixx", 0, 0),
            ("iyy", 1, 1),
            ("izz", 2, 2),
            ("ixy", 0, 1),
            ("ixz", 0, 2),
            ("iyz", 1, 2),
        ] {
            let slot = tensor
                .attribute_node(k)
                .ok_or("missing inertia component")?;
            edits.push((slot.range_value(), t[row][col].to_string()));
        }
    }
    edits.sort_by_key(|(range, _)| range.start);
    let mut out = String::with_capacity(xml.len());
    let mut next = 0;
    for (range, value) in edits {
        out.push_str(&xml[next..range.start]);
        out.push_str(&value);
        next = range.end;
    }
    out.push_str(&xml[next..]);
    Ok(out)
}
