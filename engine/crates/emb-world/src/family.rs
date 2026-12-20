//! Counter-based independent draws for editable Engine scenes.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

fn unique<'a>(items: &'a mut Value, id: &str) -> Result<&'a mut Value, String> {
    let mut found = items
        .as_array_mut()
        .ok_or("expected list")?
        .iter_mut()
        .filter(|v| v["id"] == id);
    let item = found.next().ok_or_else(|| format!("unknown target {id}"))?;
    if found.next().is_some() {
        return Err(format!("ambiguous target {id}"));
    }
    Ok(item)
}

pub fn sample(source: &str, seed: u64, index: u64, attempt: u64) -> Result<String, String> {
    let mut scene: Value = serde_json::from_str(source).map_err(|e| e.to_string())?;
    let obj = scene.as_object_mut().ok_or("expected scene")?;
    if !obj.get("bodies").is_some_and(Value::is_array) {
        return Err("expected bodies".into());
    }
    let specs = obj.remove("variations").unwrap_or(json!([]));
    let mut seen = HashSet::new();
    for s in specs.as_array().ok_or("expected variations list")? {
        let body = s["body"].as_str().ok_or("expected body")?;
        let field = s["field"].as_str().ok_or("expected field")?;
        let part = if s["part"].is_null() {
            None
        } else {
            Some(s["part"].as_str().ok_or("expected part")?)
        };
        let visual = match s.get("visual") {
            Some(x) => Some(x.as_str().ok_or("expected visual id")?),
            None => None,
        };
        if visual.is_some() && part.is_some() {
            return Err("choose either part or visual".into());
        }
        if !seen.insert((body, part, visual, field)) {
            return Err(format!("repeated variation {field}"));
        }
        let target = unique(&mut scene["bodies"], body)?;
        let target = if let Some(id) = visual {
            if !matches!(field, "rgba" | "scale" | "pos") {
                return Err("unsupported visual variation".into());
            }
            unique(&mut target["visuals"], id)?
        } else if let Some(id) = part {
            unique(&mut target["parts"], id)?
        } else {
            if field != "pos" {
                return Err("only pos may vary on a body".into());
            }
            target
        };
        let size = match field {
            "pos" => 3,
            "rgba" => 4,
            "scale" | "density" | "friction" => 1,
            "size" if target["kind"] == "box" => 3,
            "radius" if target["kind"] == "sphere" || target["kind"] == "cylinder" => 1,
            "height" if target["kind"] == "cylinder" => 1,
            _ => return Err(format!("unsupported variation {field}")),
        };
        let mut result = vec![];
        for channel in 0..size {
            let read = |name: &str| {
                let v = &s[name];
                let x = if size == 1 {
                    v
                } else {
                    &v.as_array()
                        .filter(|a| a.len() == size)
                        .ok_or("invalid range dimension")?[channel]
                };
                x.as_f64().ok_or("expected numeric range")
            };
            let (lo, hi) = (read("min")?, read("max")?);
            if hi < lo
                || !(hi - lo).is_finite()
                || match field {
                    "pos" => false,
                    "rgba" => lo < 0. || hi > 1.,
                    "friction" => lo < 0.,
                    _ => lo <= 0.,
                }
            {
                return Err(format!("invalid {field} range"));
            }
            let part_key = match visual {
                Some(id) => json!(["visual", id]),
                None => json!(part),
            };
            let key = json!([
                "emb.family.v1",
                seed,
                index,
                attempt,
                body,
                part_key,
                field,
                channel
            ]);
            let digest = Sha256::digest(key.to_string().as_bytes());
            let bits = u64::from_be_bytes(digest[..8].try_into().unwrap()) >> 11;
            let u = bits as f64 / ((1u64 << 53) as f64);
            result.push(json!(lo + (hi - lo) * u));
        }
        target[field] = if size == 1 {
            result.remove(0)
        } else {
            Value::Array(result)
        };
    }
    scene["sample"] =
        json!({"seed":seed,"index":index,"attempt":attempt,"sampler":"emb.family.v1"});
    Ok(scene.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn scene() -> Value {
        json!({"bodies":[{"id":"b","parts":[{"id":"p","kind":"box"}]}],"variations":[
 {"body":"b","field":"pos","min":[0,1,2],"max":[2,3,4]},
 {"body":"b","part":"p","field":"density","min":30,"max":50}]})
    }
    #[test]
    fn order_independent() {
        let mut s = scene();
        let draw = |s: &Value, i, a| -> Value {
            serde_json::from_str(&sample(&s.to_string(), 8, i, a).unwrap()).unwrap()
        };
        let first = draw(&s, 1, 0);
        s["variations"].as_array_mut().unwrap().reverse();
        assert_eq!(first, draw(&s, 1, 0));
        for (i, a) in [(1, 1), (2, 0)] {
            assert_ne!(first["bodies"], draw(&s, i, a)["bodies"]);
        }
    }
    #[test]
    fn validates_domains() {
        for (field, value) in [
            ("body", json!("none")),
            ("part", json!("none")),
            ("field", json!("radius")),
            ("min", json!(-1)),
            ("max", json!(2)),
        ] {
            let mut s = scene();
            s["variations"][1][field] = value;
            assert!(sample(&s.to_string(), 0, 0, 0).is_err());
        }
    }
}

#[cfg(test)]
#[test]
fn independent_visual_draws_preserve_physics() {
    let mut doc = json!({"bodies":[{"id":"arm","parts":[{"id":"box","kind":"box"}],"visuals":[{"id":"shell"}]}],
      "variations":[{"body":"arm","part":"box","field":"density","min":200,"max":500}]});
    let draw = |s: &Value| {
        serde_json::from_str::<Value>(&sample(&s.to_string(), 123, 1, 0).unwrap()).unwrap()
    };
    let baseline = draw(&doc);
    doc["variations"].as_array_mut().unwrap().push(
        json!({"body":"arm","visual":"shell","field":"rgba","min":[0,0,0,1],"max":[1,1,1,1]}),
    );
    let s = draw(&doc);
    assert_eq!(s["bodies"][0]["parts"], baseline["bodies"][0]["parts"]);
    assert_eq!(s["bodies"][0]["visuals"][0]["rgba"][3], 1.);
    doc["variations"][1]["field"] = json!("density");
    assert!(sample(&doc.to_string(), 123, 1, 0).is_err());
}
