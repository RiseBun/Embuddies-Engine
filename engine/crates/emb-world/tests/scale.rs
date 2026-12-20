use emb_world::{edit::edit, scene::properties};
use serde_json::{json, Value};

fn object() -> Value {
    json!({"bodies":[{"id":"prop","joint":{"type":"free"},"pos":[0,0,1],
        "parts":[{"id":"a","kind":"sphere","radius":0.04,"scale":1.2,"pos":[0.02,0,0]},
                 {"id":"b","kind":"box","size":[0.05,0.1,0.2],"pos":[-0.1,0,0]}]}]})
}
fn scale(doc: &Value, factor: f64) -> Result<Value, String> {
    let req = json!({"ops":[{"op":"scale_body","body":"prop","factor":factor,"keep_bottom":true}]});
    let raw = edit(&doc.to_string(), &req.to_string())?.0;
    Ok(serde_json::from_str(&raw).unwrap())
}
#[test]
fn compound_scale_is_reversible_and_preserves_bottom() {
    let base = object();
    let half = scale(&base, 0.5).unwrap();
    let body = &half["bodies"][0];
    assert_eq!(body["pos"][2], 0.95);
    assert_eq!(body["parts"][0]["scale"], 0.6);
    let props = |s: &Value| {
        let b = &s["bodies"][0];
        properties(b, b["parts"].as_array().unwrap()).unwrap()
    };
    let (m, c, t) = props(&base);
    let (n, d, u) = props(&half);
    assert!((m - 8. * n).abs() < 1e-12);
    for i in 0..3 {
        assert!((c[i] - 2. * d[i]).abs() < 1e-12);
        for j in 0..3 {
            assert!((t[i][j] - 32. * u[i][j]).abs() < 1e-12);
        }
    }
    let restored = scale(&half, 2.).unwrap();
    assert_eq!(props(&restored), props(&base));
}
#[test]
fn scale_rejects_calibrated_inertia_and_hierarchies() {
    let mut doc = object();
    doc["bodies"][0]["inertial"] =
        json!({"mass":1,"com":[0,0,0],"tensor":[[1,0,0],[0,1,0],[0,0,1]]});
    assert!(scale(&doc, 1.5).unwrap_err().contains("inertia locks"));
    let mut doc = object();
    doc["bodies"][0]["joint"] = json!({"type":"fixed"});
    doc["bodies"].as_array_mut().unwrap().push(
        json!({"id":"child","parent":"prop","parts":[{"id":"shape","kind":"sphere","radius":0.1}]}),
    );
    assert!(scale(&doc, 1.5).unwrap_err().contains("standalone"));
}
