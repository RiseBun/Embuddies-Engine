//! Atomic edits to authored Engine JSON. Validate and compile before publication.
use crate::{graph, scene};
use serde_json::{json, Value};
use std::collections::HashSet;
type R<T> = Result<T, String>;
const GEOMETRY: &[&str] = &[
    "kind", "size", "height", "radius", "vertices", "faces", "profile", "sectors", "path",
    "operands", "source", "segments",
];
fn fields(v: &Value, allowed: &[&str]) -> R<()> {
    let obj = v.as_object().ok_or("expected object")?;
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("unsupported field {key}"));
        }
    }
    Ok(())
}
fn id<'a>(v: &'a Value, key: &str) -> R<&'a str> {
    v[key]
        .as_str()
        .filter(|x| !x.is_empty())
        .ok_or_else(|| format!("missing {key}"))
}
fn index(list: &Value, key: &str) -> R<usize> {
    list.as_array()
        .ok_or("expected array")?
        .iter()
        .position(|v| v["id"] == key)
        .ok_or_else(|| format!("unknown id {key}"))
}
fn merge(target: &mut Value, values: &Value, allowed: &[&str]) -> R<()> {
    fields(values, allowed)?;
    let changes = values.as_object().unwrap();
    if changes.is_empty() {
        return Err("empty changes".into());
    }
    target
        .as_object_mut()
        .ok_or("expected object")?
        .extend(changes.clone());
    Ok(())
}
fn mutable_mass(body: &Value) -> R<()> {
    if body.get("inertial").is_some() {
        return Err("measured inertia locks shape and mass".into());
    }
    Ok(())
}
fn place(doc: &mut Value, op: &Value, i: usize) -> R<()> {
    fields(op, &["op", "body", "anchor", "side", "gap", "offset"])?;
    let body = &doc["bodies"][i];
    let name = id(body, "id")?;
    let anchor = id(op, "anchor")?;
    if !body["parent"].is_null()
        || !matches!(
            body["joint"]["type"].as_str(),
            None | Some("fixed" | "free")
        )
    {
        return Err("place requires a fixed or free root".into());
    }
    let (axis, sign) = match id(op, "side")? {
        "+x" => (0, 1.),
        "-x" => (0, -1.),
        "+y" => (1, 1.),
        "-y" => (1, -1.),
        "+z" => (2, 1.),
        "-z" => (2, -1.),
        _ => return Err("expected signed axis".into()),
    };
    let gap = match op.get("gap") {
        None => 0.,
        Some(v) => v.as_f64().filter(|g| *g >= 0.).ok_or("invalid gap")?,
    };
    let vec3 = |v: Option<&Value>| -> R<[f64; 3]> {
        match v {
            None => Ok([0.; 3]),
            Some(x) => serde_json::from_value(x.clone()).map_err(|e| e.to_string()),
        }
    };
    let offset = vec3(op.get("offset"))?;
    if offset[axis] != 0. {
        return Err("use gap along the placement axis".into());
    }
    let mut pos = vec3(body.get("pos"))?;
    let (current, _) = graph::transaction(&doc.to_string(), "{}")?;
    let compiled = scene::compile(current.as_bytes())?;
    let bounds = compiled.world.part_bounds();
    let a = compiled
        .labels
        .iter()
        .position(|(_, p)| p == anchor)
        .ok_or("unknown anchor part")?;
    let mut parent = Some(compiled.labels[a].0.as_str());
    while let Some(p) = parent {
        if p == name {
            return Err("cannot anchor to own subtree".into());
        }
        let k = index(&doc["bodies"], p)?;
        parent = doc["bodies"][k]["parent"].as_str();
    }
    for k in 0..3 {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for (b, (owner, _)) in bounds.iter().zip(&compiled.labels) {
            if owner == name {
                lo = lo.min(b[0][k]);
                hi = hi.max(b[1][k]);
            }
        }
        let [l, h] = bounds[a];
        pos[k] += if k != axis {
            (l[k] + h[k] - lo - hi) * 0.5 + offset[k]
        } else if sign > 0. {
            h[k] + gap - lo
        } else {
            l[k] - gap - hi
        };
    }
    if pos.iter().any(|x| !x.is_finite()) {
        return Err("invalid placement bounds".into());
    }
    doc["bodies"][i]["pos"] = json!(pos);
    Ok(())
}
/// Scale local geometry about its body frame, never the robot hierarchy.
fn scale_body(doc: &mut Value, op: &Value, i: usize) -> R<()> {
    fields(op, &["op", "body", "factor", "keep_bottom"])?;
    let factor = op["factor"]
        .as_f64()
        .filter(|x| x.is_finite() && *x > 0.)
        .ok_or("expected positive scale factor")?;
    let floor = op
        .get("keep_bottom")
        .map(|v| v.as_bool().ok_or("expected boolean"))
        .transpose()?
        .unwrap_or(false);
    let b = &doc["bodies"][i];
    mutable_mass(b)?;
    let name = id(b, "id")?;
    if !b["parent"].is_null()
        || !matches!(b["joint"]["type"].as_str(), None | Some("fixed" | "free"))
        || doc["bodies"]
            .as_array()
            .ok_or("expected bodies")?
            .iter()
            .any(|v| v["parent"] == name)
    {
        return Err("scale requires a standalone fixed or free body".into());
    }
    let mut pos = if let Some(p) = b.get("pos") {
        serde_json::from_value::<[f64; 3]>(p.clone()).map_err(|e| e.to_string())?
    } else {
        [0.; 3]
    };
    if floor {
        let t = scene::compile(doc.to_string().as_bytes())?;
        let bottom = t
            .labels
            .iter()
            .zip(t.world.part_bounds())
            .filter(|((owner, _), _)| owner == name)
            .map(|(_, bounds)| bounds[0][2])
            .reduce(f64::min)
            .ok_or("expected a collision surface")?;
        pos[2] += (1. - factor) * (bottom - pos[2]);
        if !pos[2].is_finite() {
            return Err("invalid bottom offset".into());
        }
    }
    let b = &mut doc["bodies"][i];
    if floor {
        b["pos"] = json!(pos)
    }
    for key in ["parts", "visuals"] {
        if let Some(rows) = b.get_mut(key).and_then(Value::as_array_mut) {
            for part in rows {
                let scaled = |v: &Value| {
                    v.as_f64()
                        .map(|x| x * factor)
                        .filter(|x| x.is_finite())
                        .ok_or("invalid scaled geometry".to_owned())
                };
                for field in ["pos", "scale"] {
                    match part.get_mut(field) {
                        Some(Value::Array(a)) if a.len() == 3 => {
                            for v in a {
                                *v = json!(scaled(v)?)
                            }
                        }
                        Some(v) if field == "scale" => *v = json!(scaled(v)?),
                        None if field == "scale" => part[field] = json!(factor),
                        None => {}
                        _ => return Err("invalid local transform".into()),
                    }
                }
            }
        }
    }
    Ok(())
}
fn apply(doc: &mut Value, op: &Value) -> R<()> {
    let kind = id(op, "op")?;
    let value = &op["value"];
    if kind == "tendon" {
        fields(op, &["op", "name", "value"])?;
        fields(
            value,
            &[
                "damping",
                "stiffness",
                "springlength",
                "armature",
                "coefficients",
                "segments",
                "drive",
            ],
        )?;
        let name = id(op, "name")?;
        let t = doc["tendons"]
            .as_array_mut()
            .and_then(|xs| xs.iter_mut().find(|t| t["name"] == name))
            .ok_or("unknown tendon")?;
        for (k, v) in value.as_object().unwrap() {
            t[k] = v.clone();
        }
        return Ok(());
    }
    if kind == "add_body" {
        fields(op, &["op", "value"])?;
        id(value, "id")?;
        doc["bodies"]
            .as_array_mut()
            .ok_or("expected bodies")?
            .push(value.clone());
        return Ok(());
    }
    if kind == "goal" {
        fields(op, &["op", "value"])?;
        if doc["task"].is_null() {
            doc["task"] = json!({});
        }
        doc["task"]
            .as_object_mut()
            .ok_or("invalid task")?
            .insert("goal".into(), value.clone());
        return Ok(());
    }
    let i = index(&doc["bodies"], id(op, "body")?)?;
    if kind == "scale_body" {
        return scale_body(doc, op, i);
    }
    if kind == "place" {
        return place(doc, op, i);
    }
    let b = &mut doc["bodies"][i];
    match kind {
        "add_visual" => {
            fields(op, &["op", "body", "value"])?;
            id(value, "id")?;
            let mut allowed = GEOMETRY.to_vec();
            allowed.extend(["id", "pos", "quat", "scale", "rgba", "finish", "replaces"]);
            fields(value, &allowed)?;
            if b.get("visuals").is_none() {
                b["visuals"] = json!([]);
            }
            b["visuals"]
                .as_array_mut()
                .ok_or("expected visuals")?
                .push(value.clone());
        }
        "remove_visual" => {
            fields(op, &["op", "body", "part"])?;
            let k = index(&b["visuals"], id(op, "part")?)?;
            b["visuals"].as_array_mut().unwrap().remove(k);
            if b["visuals"].as_array().unwrap().is_empty() {
                b.as_object_mut().unwrap().remove("visuals");
            }
        }
        "visual_geometry" => {
            fields(op, &["op", "body", "part", "value"])?;
            let k = index(&b["visuals"], id(op, "part")?)?;
            let v = &mut b["visuals"][k];
            for key in GEOMETRY {
                v.as_object_mut().ok_or("expected visual")?.remove(*key);
            }
            merge(v, value, GEOMETRY)?;
        }
        "visual" => {
            fields(op, &["op", "body", "part", "value"])?;
            let k = index(&b["visuals"], id(op, "part")?)?;
            merge(
                &mut b["visuals"][k],
                value,
                &["pos", "quat", "scale", "rgba", "finish", "replaces"],
            )?;
        }
        "remove_body" => {
            fields(op, &["op", "body"])?;
            doc["bodies"].as_array_mut().unwrap().remove(i);
        }
        "body" => {
            fields(op, &["op", "body", "value"])?;
            merge(b, value, &["pos", "quat", "velocity", "omega", "gravcomp"])?;
        }
        "joint" => {
            fields(op, &["op", "body", "value"])?;
            if !matches!(b["joint"]["type"].as_str(), Some("slide" | "hinge")) {
                return Err("expected driven joint".into());
            }
            merge(
                &mut b["joint"],
                value,
                &[
                    "range",
                    "axis",
                    "kp",
                    "kd",
                    "effort",
                    "home",
                    "damping",
                    "armature",
                    "limit_response",
                ],
            )?;
        }
        "add_part" => {
            fields(op, &["op", "body", "value"])?;
            mutable_mass(b)?;
            id(value, "id")?;
            b["parts"]
                .as_array_mut()
                .ok_or("expected parts")?
                .push(value.clone());
        }
        "remove_part" | "geometry" | "part" => {
            let k = index(&b["parts"], id(op, "part")?)?;
            if kind == "remove_part" {
                fields(op, &["op", "body", "part"])?;
                mutable_mass(b)?;
                b["parts"].as_array_mut().unwrap().remove(k);
            } else {
                fields(op, &["op", "body", "part", "value"])?;
                if kind == "geometry" {
                    mutable_mass(b)?;
                    id(value, "kind")?;
                    let part = &mut b["parts"][k];
                    for key in GEOMETRY {
                        part.as_object_mut().ok_or("expected part")?.remove(*key);
                    }
                    merge(part, value, GEOMETRY)?;
                } else {
                    if b.get("inertial").is_some() {
                        fields(value, &["rgba", "finish", "friction"])?;
                    }
                    merge(
                        &mut b["parts"][k],
                        value,
                        &[
                            "pos", "quat", "scale", "density", "friction", "rgba", "finish",
                        ],
                    )?;
                }
            }
        }
        _ => return Err(format!("unknown operation {kind}")),
    }
    Ok(())
}

pub fn edit(source: &str, request: &str) -> R<(String, String)> {
    let (raw, base) = graph::transaction(source, "{}")?;
    let mut doc: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let patch: Value = serde_json::from_str(request).map_err(|e| e.to_string())?;
    fields(&patch, &["base", "ops", "max_penetration"])?;
    if let Some(expected) = patch.get("base") {
        if expected != &base {
            return Err("stale scene revision".into());
        }
    }
    let limit = match patch.get("max_penetration") {
        Some(v) => v
            .as_f64()
            .filter(|d| (0.0..=0.002).contains(d))
            .ok_or("expected max_penetration in [0,0.002]")?,
        None => 0.002,
    };
    let ops = patch["ops"].as_array().ok_or("expected ops array")?;
    if ops.len() > 128 {
        return Err("too many operations".into());
    }
    let mut touched = HashSet::new();
    for (i, op) in ops.iter().enumerate() {
        apply(&mut doc, op).map_err(|e| format!("operation {i}: {e}"))?;
        if let Some(name) = op["body"].as_str().or_else(|| op["value"]["id"].as_str()) {
            touched.insert(name);
        }
    }
    let (result, revision) = graph::transaction(&doc.to_string(), "{}")?;
    if doc["bodies"].as_array().unwrap().is_empty() {
        return Err("empty scene".into());
    }
    for body in doc["bodies"].as_array().unwrap() {
        for p in body["parts"].as_array().unwrap() {
            if let Some(d) = p.get("density") {
                if !d.as_f64().is_some_and(|x| x > 0.) {
                    return Err("invalid density".into());
                }
            }
            if let Some(v) = p.get("finish") {
                if !matches!(
                    v.as_str(),
                    Some("auto" | "steel" | "satin" | "coat" | "polymer")
                ) {
                    return Err("invalid finish".into());
                }
            }
        }
    }
    let compiled = scene::compile(result.as_bytes())?;
    crate::visual::compile(&doc, &compiled.joints, &compiled.labels)?;
    if let Some(goal) = doc["task"].get("goal") {
        let targets: Vec<f64> = serde_json::from_value(goal.clone()).map_err(|e| e.to_string())?;
        if !compiled.world.valid_target(&targets) {
            return Err("goal outside edited joint limits".into());
        }
    }
    if doc.get("variations").is_some() {
        crate::family::sample(&result, 0, 0, 0)?;
    }
    let depth = compiled.world.initial_penetration();
    if !depth.is_finite() || depth > limit {
        return Err(format!("initial penetration {depth} m exceeds {limit} m"));
    }
    let mut changed: Vec<_> = touched.into_iter().collect();
    changed.sort();
    let report = json!({"base":base,"revision":revision,"changed_bodies":changed,"operations":ops.len(),
 "penetration":depth,"joints":compiled.joints,"parts":compiled.labels,"bounds":compiled.world.part_bounds()});
    Ok((result, report.to_string()))
}
