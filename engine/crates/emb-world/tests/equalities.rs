use emb_world::scene::compile;
use serde_json::{json, Value};
const CHAIN: &[u8] = include_bytes!("../../../../examples/weld-chain.json");
const BALL: &[u8] = include_bytes!("../../../../examples/spherical.json");
fn parse(v: &Value) -> Result<emb_world::scene::Scene, String> {
    compile(&serde_json::to_vec(v).unwrap())
}

#[test]
fn weld_matching_anchor_in_rotated_frames() {
    let mut v: Value = serde_json::from_slice(CHAIN).unwrap();
    for e in v["equalities"].as_array_mut().unwrap() {
        e.as_object_mut().unwrap().remove("local_a");
    }
    let mut w = parse(&v).unwrap().world;
    w.advance(&[0.25], 400).unwrap();
    assert_eq!(w.equality_residuals().len(), 6);
    assert!(w
        .equality_residuals()
        .iter()
        .flatten()
        .all(|x| x.abs() < 1e-4));
}

#[test]
fn reject_bad_equality_metadata() {
    let mut v: Value = serde_json::from_slice(CHAIN).unwrap();
    for e in [
        json!({"type":"joint","a":"segment1"}),
        json!({"type":"connect","a":"shaft","b":"shaft"}),
        json!({"type":"weld","a":"missing"}),
        json!({"type":"weld","a":"shaft","locala":[0,0,1]}),
        json!({"type":"weld","a":"shaft","local_b":[1,2,3]}),
    ] {
        v["equalities"] = json!([e]);
        assert!(parse(&v).is_err());
    }
    v["equalities"] = Value::Array(vec![json!({"type":"weld","a":"shaft"}); 5]);
    assert!(parse(&v).is_err());
}

#[test]
fn ball_offset_and_pivot_validation() {
    let mut v: Value = serde_json::from_slice(BALL).unwrap();
    let j = &mut v["bodies"][0]["joint"];
    j["anchor"] = json!([0.1, 0.01, 0.05]);
    j["pivot"] = json!([0.1, 0.01, 1.05]);
    let mut w = parse(&v).unwrap().world;
    w.advance(&[], 500).unwrap();
    assert!(w.pin_errors()[0] < 1e-4);
    v["bodies"][0]["joint"]["pivot"] = json!([0, 0, 0]);
    assert!(parse(&v).is_err());
}
