//! Deterministic scene transactions with checks at the Rust boundary.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    io::{Read, Write},
    path::Path,
};

fn check_id(x: &Value, ids: &mut HashSet<String>) -> Result<String, String> {
    let s = x["id"].as_str().ok_or("missing id")?;
    if s.is_empty()
        || s.len() > 46
        || !s.as_bytes()[0].is_ascii_alphabetic()
        || !s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        || !ids.insert(s.to_string())
    {
        return Err(format!("bad or duplicate id {s}"));
    }
    Ok(s.to_string())
}
fn vector(v: &Value, n: usize) -> Result<Vec<f64>, String> {
    let a = v.as_array().ok_or("expected vector")?;
    if a.len() != n {
        return Err("bad dimension".into());
    }
    a.iter()
        .map(|x| {
            x.as_f64()
                .filter(|z| z.is_finite())
                .ok_or("non numeric".into())
        })
        .collect()
}
fn pose(v: &Value) -> Result<(), String> {
    if let Some(p) = v.get("pos") {
        vector(p, 3)?;
    }
    if let Some(q) = v.get("quat") {
        if (vector(q, 4)?.iter().map(|x| x * x).sum::<f64>() - 1.).abs() > 1e-5 {
            return Err("non-unit quaternion".into());
        }
    }
    Ok(())
}
pub fn transaction(source: &str, edits: &str) -> Result<(String, String), String> {
    let mut doc: Value = serde_json::from_str(source).map_err(|e| e.to_string())?;
    let patch: Value = serde_json::from_str(edits).map_err(|e| e.to_string())?;
    let changes = patch.as_object().ok_or("expected patch map")?;
    let mut ids = HashSet::new();
    let mut parents = HashSet::new();
    let apply = |node: &mut Value| -> Result<(), String> {
        if let Some(delta) = node["id"].as_str().and_then(|s| changes.get(s)) {
            for (k, v) in delta.as_object().ok_or("expected properties")? {
                if matches!(k.as_str(), "id" | "parts") {
                    return Err("immutable identity or parts".into());
                }
                node[k] = v.clone();
            }
        }
        pose(node)
    };
    if let Some(dt) = doc.get("dt") {
        if dt.as_f64().unwrap_or(0.) <= 0. {
            return Err("invalid dt".into());
        }
    }
    for b in doc
        .get_mut("bodies")
        .and_then(Value::as_array_mut)
        .ok_or("expected bodies")?
    {
        let name = check_id(b, &mut ids)?;
        apply(b)?;
        let kind = b["joint"]["type"].as_str().unwrap_or("fixed");
        if !b["parent"].is_null()
            && (matches!(kind, "free" | "ball")
                || !parents.contains(b["parent"].as_str().ok_or("invalid parent")?))
        {
            return Err("invalid parent order or child joint".into());
        }
        parents.insert(name);
        match kind {
            "free" | "ball" | "fixed" => {}
            "slide" | "hinge" => {
                let j = &b["joint"];
                let limits = vector(&j["range"], 2)?;
                if limits[0] >= limits[1] || vector(&j["axis"], 3)?.iter().all(|x| *x == 0.) {
                    return Err("invalid joint".into());
                }
            }
            "compound" => {
                let axes = b["joint"]["axes"]
                    .as_array()
                    .ok_or("missing compound axes")?;
                if !(2..=6).contains(&axes.len()) {
                    return Err("invalid axis count".into());
                }
                for j in axes {
                    let limits = vector(&j["range"], 2)?;
                    if !matches!(j["type"].as_str(), Some("hinge" | "slide"))
                        || limits[0] >= limits[1]
                        || vector(&j["axis"], 3)?.iter().all(|x| *x == 0.)
                    {
                        return Err("invalid compound axis".into());
                    }
                }
            }
            _ => return Err("unsupported joint".into()),
        }
        let parts = b["parts"].as_array_mut().ok_or("missing parts")?;
        if parts.is_empty() {
            return Err("empty body".into());
        }
        for p in parts {
            check_id(p, &mut ids)?;
            apply(p)?;
            if let Some(c) = p.get("rgba") {
                if vector(c, 4)?.iter().any(|v| !(0.0..=1.0).contains(v)) {
                    return Err("invalid color".into());
                }
            }
            if p["kind"] == "box" && vector(&p["size"], 3)?.iter().any(|x| *x <= 0.) {
                return Err("invalid box".into());
            }
        }
    }
    if changes.keys().any(|k| !ids.contains(k)) {
        return Err("unknown id".into());
    }
    let text = doc.to_string();
    let hash = format!("{:x}", Sha256::digest(text.as_bytes()));
    Ok((text, hash))
}
/// Install verified bytes with no partially visible cache entries.
pub fn install(source: &Path, cache: &Path, hash: &str) -> Result<String, String> {
    if hash.len() != 64 || !hash.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("invalid digest".into());
    }
    fn io(e: std::io::Error) -> String {
        e.to_string()
    }
    std::fs::create_dir_all(cache).map_err(io)?;
    let out = cache.join(hash);
    let tmp = cache.join(format!(
        ".{}.{}.{}",
        hash,
        std::process::id(),
        emb_core::WorldId::allocate().0
    ));
    let mut reader = std::fs::File::open(source)
        .map_err(io)?
        .take(256 * 1024 * 1024 + 1);
    let mut writer = std::fs::File::create_new(&tmp).map_err(io)?;
    let result = (|| {
        let mut h = Sha256::new();
        let mut buf = [0; 65536];
        let mut count = 0;
        loop {
            let n = reader.read(&mut buf).map_err(io)?;
            if n == 0 {
                break;
            }
            count += n;
            h.update(&buf[..n]);
            writer.write_all(&buf[..n]).map_err(io)?;
        }
        if count > 256 * 1024 * 1024 || format!("{:x}", h.finalize()) != hash {
            return Err("invalid asset bytes".into());
        }
        writer.sync_all().map_err(io)?;
        std::fs::rename(&tmp, &out).map_err(io)?;
        Ok(out.to_string_lossy().into_owned())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(tmp);
    }
    result
}
#[test]
fn reject_bad_parent() {
    assert!(transaction(
        r#"{"bodies":[{"id":"child","parent":"child","parts":[]}]}"#,
        "{}"
    )
    .is_err());
}

#[test]
fn malformed_document_is_a_validation_error() {
    for input in ["1", "[]", "null", "true", "{}", r#"{"bodies":4}"#] {
        assert_eq!(transaction(input, "{}").unwrap_err(), "expected bodies");
    }
}
