//! Render-only surfaces. Collision labels remain the prefix of camera labels.
use emb_dynamics::camera::visual::{Rig, Surface};
use emb_geometry::{asset, recipe};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
type R<T> = Result<T, String>;
type V = [f64; 3];
pub type Label = (String, String);
pub struct Visuals {
    pub rig: std::sync::Arc<Rig>,
    pub labels: Vec<Label>,
    /// Source part index for camera-only surfaces derived from a collision mesh.
    pub source_parts: Vec<Option<usize>>,
    pub colors: Vec<V>,
    pub materials: Vec<[f64; 2]>,
}
pub fn finish(v: &Value) -> R<[f64; 2]> {
    match v.get("finish").map(Value::as_str) {
        None | Some(Some("auto")) => Ok([0.22, 0.46]),
        Some(Some("steel")) => Ok([0.91, 0.22]),
        Some(Some("satin")) => Ok([0.72, 0.42]),
        Some(Some("coat")) => Ok([0.28, 0.29]),
        Some(Some("polymer")) => Ok([0.04, 0.64]),
        _ => Err("unknown finish".into()),
    }
}
fn vec3(v: &Value, k: &str, default: V) -> R<V> {
    match v.get(k) {
        Some(a) => serde_json::from_value(a.clone()).map_err(|e| e.to_string()),
        None => Ok(default),
    }
}
pub fn compile(doc: &Value, joints: &[String], parts: &[Label]) -> R<Option<Visuals>> {
    let nodes = doc["bodies"].as_array().ok_or("missing bodies")?;
    let original_mesh = |p: &Value| p["kind"] == "mesh" && p.get("mesh_inertia").is_some();
    if !nodes.iter().any(|b| {
        b.get("visuals").is_some()
            || b["parts"]
                .as_array()
                .is_some_and(|a| a.iter().any(original_mesh))
    }) {
        return Ok(None);
    }
    let mut labels = parts.to_vec();
    let mut source_parts = vec![None; parts.len()];
    let mut used: HashSet<_> = labels.iter().cloned().collect();
    let mut fixed = HashMap::<&str, V>::new();
    let mut surfaces = vec![];
    let mut free = vec![];
    let mut ordinal = 0;
    let mut hidden = vec![];
    let mut colors = vec![];
    let mut materials = vec![];
    let mut points = 0;
    let mut triangles = 0;
    for b in nodes {
        let name = b["id"].as_str().ok_or("body id")?;
        let link = joints.iter().position(|x| x == name);
        let mut offset = [0.; 3];
        if link.is_none() && !matches!(b["joint"]["type"].as_str(), Some("free" | "ball")) {
            let parent = match b["parent"].as_str() {
                Some(id) => *fixed.get(id).ok_or("invalid fixed visual parent")?,
                None => [0.; 3],
            };
            let pos = vec3(b, "pos", [0.; 3])?;
            offset = std::array::from_fn(|i| pos[i] + parent[i]);
            fixed.insert(name, offset);
        }
        let floating = matches!(b["joint"]["type"].as_str(), Some("free" | "ball"));
        if floating {
            ordinal += 1
        }
        let explicit = match b.get("visuals") {
            Some(list) => list.as_array().ok_or("expected visuals array")?.as_slice(),
            None => &[],
        };
        // An explicit replacement always wins. Otherwise read the current edited
        // part directly, without copying any vertices into the persistent scene.
        let originals = b["parts"].as_array().into_iter().flatten().filter(|p| {
            original_mesh(p)
                && !explicit.iter().any(|v| {
                    v["replaces"]
                        .as_array()
                        .is_some_and(|ids| ids.contains(&p["id"]))
                })
        });
        for (v, derived) in explicit
            .iter()
            .map(|v| (v, false))
            .chain(originals.map(|v| (v, true)))
        {
            let id = v["id"]
                .as_str()
                .filter(|x| !x.is_empty())
                .ok_or("missing visual id")?;
            let mut label = (name.to_string(), id.to_string());
            if derived {
                let source = parts
                    .iter()
                    .position(|p| p == &label)
                    .ok_or("missing mesh source")?;
                hidden.push(source);
                source_parts.push(Some(source));
                while used.contains(&label) {
                    label.1.push_str("@surface");
                }
            } else {
                source_parts.push(None);
            }
            if !used.insert(label.clone()) {
                return Err("duplicate camera label".into());
            }
            labels.push(label);
            if let Some(replace) = v.get("replaces") {
                for part in replace.as_array().ok_or("expected collision ids")? {
                    let p = part.as_str().ok_or("invalid collision id")?;
                    hidden.push(
                        parts
                            .iter()
                            .position(|(a, b)| a == name && b == p)
                            .ok_or("unknown visual replacement")?,
                    );
                }
            }
            let rgba: [f64; 4] =
                serde_json::from_value(v["rgba"].clone()).map_err(|e| e.to_string())?;
            if !rgba.iter().all(|x| (0.0..=1.).contains(x)) {
                return Err("invalid visual rgba".into());
            }
            colors.push([rgba[0], rgba[1], rgba[2]]);
            materials.push(finish(v)?);
            let (mut vertices, faces) = if v["kind"] == "surface" {
                let mesh = (
                    serde_json::from_value(v["vertices"].clone()).map_err(|e| e.to_string())?,
                    serde_json::from_value(v["faces"].clone()).map_err(|e| e.to_string())?,
                );
                let scale = if let Some(s) = v["scale"].as_f64() {
                    [s; 3]
                } else {
                    vec3(v, "scale", [1.; 3])?
                };
                let q = match v.get("quat") {
                    None => [1., 0., 0., 0.],
                    Some(x) => serde_json::from_value(x.clone()).map_err(|e| e.to_string())?,
                };
                asset::transform_visual(mesh, scale, q, vec3(v, "pos", [0.; 3])?)?
            } else {
                recipe::recipe(v.to_string().as_bytes())?
            };
            points += vertices.len();
            triangles += faces.len();
            if surfaces.len() >= 1024 || points > 3_000_000 || triangles > 1_000_000 {
                return Err("visual geometry budget".into());
            }
            for p in &mut vertices {
                for i in 0..3 {
                    p[i] += offset[i]
                }
            }
            if floating {
                free.push((surfaces.len(), ordinal - 1));
            }
            surfaces.push(Surface {
                link,
                vertices,
                faces,
            });
        }
    }
    if surfaces.is_empty() {
        return Ok(None);
    }
    hidden.sort_unstable();
    hidden.dedup();
    let rig = Rig::mounted(hidden, surfaces, &free, None)?;
    Ok(Some(Visuals {
        rig: rig.into(),
        source_parts,
        labels,
        colors,
        materials,
    }))
}

pub fn from_json(raw: &str, joints: &[String], parts: &[Label]) -> R<Visuals> {
    let doc = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    compile(&doc, joints, parts)?.ok_or_else(|| "no visual surfaces".into())
}
