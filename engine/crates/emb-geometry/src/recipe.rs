//! File-free, bounded recipes shared by Studio, the native API and the CLI.
use crate::{
    partition::csg,
    solid,
    sweep::{self, Mesh},
};
use serde_json::Value;
pub fn recipe(raw: &[u8]) -> Result<Mesh, String> {
    if raw.len() > 16_000_000 {
        return Err("recipe too large".into());
    }
    let v: Value = serde_json::from_slice(raw).map_err(|e| e.to_string())?;
    build(&v, 0, &mut 64)
}
pub(crate) fn build(v: &Value, depth: usize, left: &mut usize) -> Result<Mesh, String> {
    if depth > 8 || *left == 0 {
        return Err("recipe too complex".into());
    }
    *left -= 1;
    let kind = v["kind"].as_str().ok_or("missing kind")?;
    let scalar = |name: &str| {
        v[name]
            .as_f64()
            .filter(|x| *x > 0.)
            .ok_or_else(|| format!("invalid {name}"))
    };
    let profile =
        || serde_json::from_value::<Vec<[f64; 2]>>(v["profile"].clone()).map_err(|e| e.to_string());
    let sectors = || match v.get("sectors") {
        Some(n) => n
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .ok_or("invalid sectors"),
        None => Ok(48),
    };
    let mesh = match kind {
        "box" => solid::primitive(
            "box",
            serde_json::from_value(v["size"].clone()).map_err(|e| e.to_string())?,
        )?,
        "sphere" => {
            let r = scalar("radius")?;
            let mut p = vec![[0., -r]];
            for i in 1..16 {
                let (s, c) = (std::f64::consts::PI * i as f64 / 16.).sin_cos();
                p.push([r * s, -r * c]);
            }
            p.push([0., r]);
            solid::lathe(&p, 32)?
        }
        "cylinder" => {
            let r = scalar("radius")?;
            let z = scalar("height")? * 0.5;
            solid::lathe(&[[0., -z], [r, -z], [r, z], [0., z]], sectors()?)?
        }
        "bevel" => {
            let segments = v["segments"]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("expected integer segments")?;
            let source = build(&v["source"], depth + 1, left)?;
            crate::partition::bevel::bevel(source, scalar("radius")?, segments)?
        }
        "lathe" => solid::lathe(&profile()?, sectors()?)?,
        "mesh" => (
            serde_json::from_value(v["vertices"].clone()).map_err(|e| e.to_string())?,
            serde_json::from_value(v["faces"].clone()).map_err(|e| e.to_string())?,
        ),
        "sweep" => {
            let p = profile()?;
            let path: Vec<[f64; 3]> =
                serde_json::from_value(v["path"].clone()).map_err(|e| e.to_string())?;
            if p.len().saturating_mul(path.len()) > 10000 {
                return Err("sweep budget".into());
            }
            sweep::sweep(p, path)?
        }
        "union" | "intersection" | "difference" => {
            let ops = v["operands"].as_array().ok_or("missing solid operands")?;
            if !(2..=16).contains(&ops.len()) {
                return Err("expected 2..16 operands".into());
            }
            let mut parts = Vec::new();
            for op in ops {
                parts.push(build(op, depth + 1, left)?)
            }
            csg::combine(kind, parts)?
        }
        _ => return Err("unknown recipe kind".into()),
    };
    let vec3 = |name: &str, default: [f64; 3]| match v.get(name) {
        Some(value) => serde_json::from_value(value.clone()).map_err(|e| e.to_string()),
        None => Ok(default),
    };
    let scale = if let Some(s) = v["scale"].as_f64() {
        [s; 3]
    } else {
        vec3("scale", [1.; 3])?
    };
    let quat = match v.get("quat") {
        Some(q) => serde_json::from_value(q.clone()).map_err(|e| e.to_string())?,
        None => [1., 0., 0., 0.],
    };
    solid::transform(mesh, scale, quat, vec3("pos", [0.; 3])?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::decompose;
    #[test]
    fn rotated_tool_and_nested_ops() {
        let m=recipe(br#"{"kind":"difference","scale":[2,1,1],"operands":[
 {"kind":"intersection","operands":[{"kind":"box","size":[2,2,2]},{"kind":"box","size":[2,2,4]}]},
 {"kind":"box","size":[0.25,0.25,4],"pos":[0.5,0,0],"quat":[0.9238795325112867,0,0,0.3826834323650898]},
 {"kind":"box","size":[0.25,0.25,4],"pos":[-0.5,0,0]}]}"#).unwrap();
        let expected = 15.5;
        assert!((solid::moments(m.clone()).unwrap().0 - expected).abs() < 1e-9);
        let sum: f64 = decompose(m)
            .unwrap()
            .into_iter()
            .map(|m| solid::moments(m).unwrap().0)
            .sum();
        assert!((sum - expected).abs() < 1e-9);
    }
    #[test]
    fn invalid() {
        for input in [
            r#"{"kind":"file","file":"asset.stl"}"#,
            r#"{"kind":"union","operands":[]}"#,
            r#"{"kind":"cylinder","height":1,"radius":1,"sectors":2}"#,
        ] {
            assert!(recipe(input.as_bytes()).is_err())
        }
    }
    #[test]
    fn round_bore() {
        let m=recipe(br#"
{"kind":"difference","operands":[{"kind":"box","size":[0.32,0.24,0.04]},{"kind":"cylinder","radius":0.045,"height":0.1}]}
"#).unwrap();
        let vol = solid::moments(m.clone()).unwrap().0;
        let cells = decompose(m).unwrap();
        assert_eq!(cells.len(), 48);
        let expected =
            0.04 * (0.32 * 0.24 - 24. * 0.045_f64.powi(2) * (std::f64::consts::TAU / 48.).sin());
        assert!((vol - expected).abs() < 1e-10)
    }
}
