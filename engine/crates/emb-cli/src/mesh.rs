//! Standalone mesh authoring for tools, CI and headless asset workers.
use emb_geometry::{
    asset, hull, partition, solid,
    sweep::{self, Mesh},
};
use serde_json::{json, Value};
use std::{
    ffi::OsString,
    fs::File,
    io::{Read, Write},
    path::Path,
};

const HELP: &str = "emb mesh INPUT [OUTPUT] [--scale FACTOR] [--density KG_M3] [--convex]
Input: STL, OBJ or JSON recipe (box, cylinder, sphere, lathe, sweep).
Output: OBJ, binary STL or a standalone Engine JSON scene. Existing files are never overwritten.
Without OUTPUT, print only mass and geometry properties. All lengths in metres.";

fn format(p: &Path) -> Result<String, String> {
    p.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .ok_or("missing extension".into())
}
fn recipe(raw: &[u8]) -> Result<Mesh, String> {
    let v: Value = serde_json::from_slice(raw).map_err(|e| e.to_string())?;
    let scalar = |name: &str| {
        v[name]
            .as_f64()
            .ok_or_else(|| format!("missing numeric {name}"))
    };
    let profile =
        || serde_json::from_value::<Vec<[f64; 2]>>(v["profile"].clone()).map_err(|e| e.to_string());
    match v["kind"].as_str().unwrap_or("") {
        "box" => solid::primitive(
            "box",
            serde_json::from_value(v["size"].clone()).map_err(|e| e.to_string())?,
        ),
        "sphere" => {
            // Stay within the native convex cell vertex budget (482 vertices).
            let r = scalar("radius")?;
            let mut p = vec![[0., -r]];
            for i in 1..16 {
                let (s, c) = (std::f64::consts::PI * i as f64 / 16.).sin_cos();
                p.push([r * s, -r * c]);
            }
            p.push([0., r]);
            solid::lathe(&p, 32)
        }
        "cylinder" => {
            let d = scalar("radius")? * 2.;
            solid::primitive("cylinder", [d, d, scalar("height")?])
        }
        "lathe" => solid::lathe(
            &profile()?,
            match v.get("sectors") {
                Some(n) => n
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or("invalid sectors")?,
                None => 48,
            },
        ),
        "sweep" => sweep::sweep(
            profile()?,
            serde_json::from_value(v["path"].clone()).map_err(|e| e.to_string())?,
        ),
        _ => Err("unknown recipe kind".into()),
    }
}
pub fn run(args: impl Iterator<Item = OsString>) -> Result<(), String> {
    let mut args = args.peekable();
    let Some(input) = args.next() else {
        return Err(HELP.into());
    };
    if input == "--help" || input == "-h" {
        println!("{HELP}");
        return Ok(());
    }
    let input = Path::new(&input);
    let mut scale = 1.0;
    let mut density = 600.0;
    let mut convex = false;
    let mut output = None;
    while let Some(key) = args.next() {
        match key.to_str() {
            Some("--convex") => convex = true,
            Some("--scale" | "--density") => {
                let val = args
                    .next()
                    .and_then(|s| s.to_str()?.parse::<f64>().ok())
                    .filter(|x| x.is_finite() && *x > 0.)
                    .ok_or("expected a positive number")?;
                if key == "--scale" {
                    scale = val
                } else {
                    density = val
                }
            }
            _ if output.is_none() && !key.to_string_lossy().starts_with('-') => output = Some(key),
            _ => return Err(HELP.into()),
        }
    }
    let mut raw = vec![];
    const LIMIT: u64 = 32 * 1024 * 1024;
    File::open(input)
        .map_err(|e| e.to_string())?
        .take(LIMIT + 1)
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    if raw.len() > LIMIT as usize {
        return Err("asset exceeds 32 MiB".into());
    }
    let ext = format(input)?;
    let mesh = if ext == "json" {
        let m = solid::transform(recipe(&raw)?, [scale; 3], [1., 0., 0., 0.], [0.; 3])?;
        if convex {
            hull::hull(m.0)?
        } else {
            m
        }
    } else {
        asset::decode(&raw, &ext, [scale; 3], convex, None)?
    };
    let (volume, center, inertia) = solid::moments(mesh.clone())?;
    let tensor = inertia.map(|r| r.map(|i| i * density));
    if !(volume * density).is_finite() || tensor.iter().flatten().any(|x| !x.is_finite()) {
        return Err("mass overflow".into());
    }
    let mut report = json!({"vertices":mesh.0.len(),"triangles":mesh.1.len(),"volume_m3":volume,
        "mass_kg":volume*density,"center_m":center,"inertia_kg_m2":tensor});
    if let Some(name) = output {
        let path = Path::new(&name);
        let fmt = format(path)?;
        let bytes = if fmt == "json" {
            let cells = partition::decompose(mesh.clone())?;
            report["collision_cells"] = json!(cells.len());
            serde_json::to_vec(&json!({"dt":0.001,"bodies":[{"id":"object","joint":{"type":"free"},
                "parts":[{"id":"surface","kind":"mesh","vertices":mesh.0,"faces":mesh.1,"density":density}]}]})).map_err(|e|e.to_string())?
        } else {
            asset::encode(mesh, &fmt)?
        };
        let mut file = File::create_new(path).map_err(|e| e.to_string())?;
        file.write_all(&bytes).map_err(|e| e.to_string())?;
    }
    println!("{report}");
    Ok(())
}
