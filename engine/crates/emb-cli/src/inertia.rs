use serde_json::{json, Value};
use std::{ffi::OsString, fs};
const HELP: &str = "emb inertia SCENE.json [QUERY.json]  query fields: q, vectors";
pub fn run(mut args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn std::error::Error>> {
    let path = args.next().ok_or(HELP)?;
    let query: Value = match args.next() {
        Some(file) => serde_json::from_slice(&fs::read(file)?)?,
        None => json!({}),
    };
    if args.next().is_some()
        || query
            .as_object()
            .ok_or(HELP)?
            .keys()
            .any(|s| !matches!(s.as_str(), "q" | "vectors"))
    {
        return Err(HELP.into());
    }
    let scene = emb_world::scene::compile(emb_world::mjcf::read_scene(path)?.as_bytes())?;
    if scene.joints.is_empty() {
        return Err("scene has no articulated coordinates".into());
    }
    let q: Vec<f64> = match query.get("q") {
        Some(x) => serde_json::from_value(x.clone())?,
        None => scene.world.state.q.clone(),
    };
    let vectors: Vec<Vec<f64>> = match query.get("vectors") {
        Some(x) => serde_json::from_value(x.clone())?,
        None => vec![],
    };
    let op = scene.world.mass_operator(&q)?;
    let lower: Vec<_> = op.entries().collect();
    let mut results = Vec::new();
    for x in vectors {
        results.push(json!({"multiply":op.multiply(&x)?,"solve":op.solve(&x)?,"solve_half":op.solve_half(&x)?}));
    }
    println!(
        "{}",
        json!({"coordinates":"articulated_before_constraints","joints":scene.joints,"excluded_free_bodies":scene.free.iter().map(|(id,_)|id).collect::<Vec<_>>(),"q":q,"lower":lower,"results":results})
    );
    Ok(())
}
