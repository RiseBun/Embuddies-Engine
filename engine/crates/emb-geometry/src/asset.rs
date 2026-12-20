//! Geometry-only import and export. No filenames, scripts or MTL files are resolved.
use crate::{
    solid::{cross, dot, sub, transform},
    sweep::Mesh,
};
use std::collections::HashMap;
use std::io::Write;
type V = [f64; 3];
const LIMIT: usize = 100_000;
fn triple<'a>(mut words: impl Iterator<Item = &'a str>) -> Result<V, String> {
    let mut v = [0.; 3];
    for x in &mut v {
        *x = words
            .next()
            .ok_or("short coordinate")?
            .parse::<f64>()
            .map_err(|_| "bad coordinate")?;
    }
    if !v.iter().all(|x| x.is_finite()) {
        return Err("nonfinite point".into());
    }
    Ok(v)
}
fn polygon(vertices: &[V], ids: &[usize], faces: &mut Vec<[usize; 3]>) -> Result<(), String> {
    if !(3..=1024).contains(&ids.len()) || faces.len() + ids.len() - 2 > LIMIT {
        return Err("face size or triangle budget".into());
    }
    if ids.len() == 3 {
        faces.push([ids[0], ids[1], ids[2]]);
        return Ok(());
    }
    let origin = vertices[ids[0]];
    let mut normal = [0.; 3];
    for pair in ids[1..].windows(2) {
        let n = cross(
            sub(vertices[pair[0]], origin),
            sub(vertices[pair[1]], origin),
        );
        for k in 0..3 {
            normal[k] += n[k]
        }
    }
    let k = (0..3)
        .max_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))
        .unwrap();
    let length = dot(normal, normal).sqrt();
    if length <= 0. || !length.is_finite() {
        return Err("degenerate polygon".into());
    }
    let mut xy = vec![];
    for &idx in ids {
        let d = sub(vertices[idx], origin);
        if dot(d, normal).abs() > length * 1e-8 * dot(d, d).sqrt().max(1.) {
            return Err("non-planar OBJ face".into());
        }
        xy.extend([d[(k + 1) % 3], d[(k + 2) % 3]])
    }
    let tris = earcutr::earcut(&xy, &[], 2).map_err(|_| "invalid polygon")?;
    if tris.len() != 3 * (ids.len() - 2) {
        return Err("invalid polygon tessellation".into());
    }
    for t in tris.chunks_exact(3) {
        let mut tri = [ids[t[0]], ids[t[1]], ids[t[2]]];
        if normal[k] < 0. {
            tri.swap(1, 2)
        }
        faces.push(tri);
    }
    Ok(())
}
fn obj(data: &[u8]) -> Result<Mesh, String> {
    let mut v = vec![];
    let mut f = vec![];
    for line in std::str::from_utf8(data)
        .map_err(|_| "invalid OBJ encoding")?
        .lines()
    {
        let mut words = line.split('#').next().unwrap_or("").split_whitespace();
        match words.next() {
            None | Some("vn" | "vt" | "g" | "o" | "s" | "mtllib" | "usemtl") => (),
            Some("v") => {
                if v.len() >= 3 * LIMIT {
                    return Err("OBJ point budget".into());
                }
                v.push(triple(words)?)
            }
            Some("f") => {
                let mut ids = vec![];
                for entry in words {
                    if ids.len() >= 1024 {
                        return Err("oversized OBJ face".into());
                    }
                    let id = entry
                        .split('/')
                        .next()
                        .unwrap_or("")
                        .parse::<i64>()
                        .map_err(|_| "invalid OBJ index")?;
                    let idx = if id < 0 { v.len() as i64 + id } else { id - 1 };
                    if idx < 0 || idx as usize >= v.len() {
                        return Err("OBJ index out of range".into());
                    }
                    ids.push(idx as usize)
                }
                polygon(&v, &ids, &mut f)?
            }
            Some(_) => return Err("unsupported OBJ directive".into()),
        }
    }
    Ok((v, f))
}
fn stl(data: &[u8]) -> Result<Mesh, String> {
    let mut v = vec![];
    let binary = data
        .get(80..84)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()) as usize)
        .is_some_and(|n| n <= LIMIT && data.len() == 84 + 50 * n);
    if binary {
        for tri in data[84..].chunks_exact(50) {
            for p in tri[12..48].chunks_exact(12) {
                v.push(std::array::from_fn(|i| {
                    f32::from_le_bytes(p[4 * i..4 * i + 4].try_into().unwrap()) as f64
                }))
            }
        }
    } else {
        let mut lines = std::str::from_utf8(data)
            .map_err(|_| "invalid STL")?
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if lines.next().and_then(|l| l.split_whitespace().next()) != Some("solid") {
            return Err("invalid STL header".into());
        }
        loop {
            let mut line = lines.next().ok_or("missing endsolid")?.split_whitespace();
            if line.clone().next() == Some("endsolid") {
                if lines.next().is_some() {
                    return Err("trailing STL data".into());
                }
                break;
            }
            if line.next() != Some("facet") || line.next() != Some("normal") || v.len() >= 3 * LIMIT
            {
                return Err("invalid STL facet".into());
            }
            triple(line)?;
            if lines.next() != Some("outer loop") {
                return Err("invalid STL loop".into());
            }
            for _ in 0..3 {
                let mut w = lines.next().ok_or("short facet")?.split_whitespace();
                if w.next() != Some("vertex") {
                    return Err("invalid STL vertex".into());
                }
                v.push(triple(w)?)
            }
            if lines.next() != Some("endloop") || lines.next() != Some("endfacet") {
                return Err("incomplete STL facet".into());
            }
        }
    }
    let faces = (0..v.len()).step_by(3).map(|i| [i, i + 1, i + 2]).collect();
    Ok((v, faces))
}
/// Visual surfaces may be open. Keep the original vertex splits at seams.
pub fn visual(data: &[u8], format: &str, scale: V, q: [f64; 4], pos: V) -> Result<Mesh, String> {
    if data.len() > 32 * 1024 * 1024 {
        return Err("visual asset budget".into());
    }
    let mesh = match format {
        "obj" => obj(data)?,
        "stl" => stl(data)?,
        _ => return Err("unknown visual format".into()),
    };
    transform_visual(mesh, scale, q, pos)
}
pub fn transform_visual((mut v, f): Mesh, scale: V, q: [f64; 4], pos: V) -> Result<Mesh, String> {
    if v.len() > 3_000_000
        || f.len() > 1_000_000
        || !scale.iter().all(|x| x.is_finite() && *x != 0.)
        || !q.iter().all(|x| x.is_finite())
        || (q.iter().map(|v| v * v).sum::<f64>() - 1.).abs() > 1e-6
    {
        return Err("bad visual transform or size".into());
    }
    let [w, x, y, z] = q;
    let u = [x, y, z];
    for p in &mut v {
        let a = std::array::from_fn(|i| p[i] * scale[i]);
        let b = cross(u, a);
        let c = cross(u, b);
        *p = std::array::from_fn(|i| pos[i] + a[i] + 2. * (w * b[i] + c[i]));
        if !p.iter().all(|x| x.is_finite()) {
            return Err("invalid visual vertex".into());
        }
    }
    Ok((v, f))
}
/// Weld exact seams only. Keep the authored surface for editing or explicitly
/// request a collision hull. Optional fitting is for interactive imports.
pub fn decode(
    data: &[u8],
    format: &str,
    scale: V,
    convex: bool,
    fit: Option<f64>,
) -> Result<Mesh, String> {
    if data.len() > 32 * 1024 * 1024 || !scale.iter().all(|x| x.is_finite() && *x != 0.) {
        return Err("mesh size or scale".into());
    }
    let (raw, mut faces) = match format {
        "obj" => obj(data)?,
        "stl" => stl(data)?,
        _ => return Err("expected STL or OBJ".into()),
    };
    if faces.len() < 4 || fit.is_some() && faces.len() > 10000 {
        return Err("triangle count".into());
    }
    let mut v = vec![];
    let mut map = HashMap::new();
    let mirror = scale.iter().filter(|&&d| d < 0.).count() % 2 != 0;
    for face in &mut faces {
        if mirror {
            face.swap(1, 2)
        }
        for i in face {
            let xyz: V = std::array::from_fn(|k| raw[*i][k] * scale[k]);
            if xyz.iter().any(|x| !x.is_finite()) {
                return Err("invalid coordinate".into());
            }
            let key = xyz.map(|x| if x == 0. { 0 } else { x.to_bits() });
            *i = *map.entry(key).or_insert_with(|| {
                v.push(xyz);
                v.len() - 1
            })
        }
    }
    if let Some(target) = fit {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &v {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k])
            }
        }
        let span = sub(hi, lo).into_iter().fold(0., f64::max);
        if !target.is_finite() || target <= 0. || span <= 0. || !span.is_finite() {
            return Err("invalid fit".into());
        }
        for p in &mut v {
            for k in 0..3 {
                p[k] = ((p[k] - lo[k]) / span - (hi[k] - lo[k]) / span * 0.5) * target
            }
        }
    }
    if convex {
        return crate::hull::hull(v);
    }
    transform((v, faces), [1.; 3], [1., 0., 0., 0.], [0.; 3])
}
pub fn encode(mesh: Mesh, format: &str) -> Result<Vec<u8>, String> {
    let (points, faces) = transform(mesh, [1.; 3], [1., 0., 0., 0.], [0.; 3])?;
    let mut out = vec![];
    if faces.len() > LIMIT || points.len() > 3 * LIMIT {
        return Err("export size".into());
    }
    match format {
        "obj" => {
            for [x, y, z] in points {
                writeln!(&mut out, "v {x:e} {y:e} {z:e}").unwrap()
            }
            for [a, b, c] in faces {
                writeln!(&mut out, "f {} {} {}", a + 1, b + 1, c + 1).unwrap()
            }
        }
        "stl" => {
            out.resize(80, 0);
            out.extend((faces.len() as u32).to_le_bytes());
            for tri in faces {
                let [a, b, c] = tri.map(|i| points[i].map(|x| x as f32 as f64));
                let n = cross(sub(b, a), sub(c, a));
                let len = dot(n, n).sqrt();
                if len <= 1e-16 || !len.is_finite() {
                    return Err("triangle loses precision in binary STL".into());
                }
                for p in [n.map(|x| x / len), a, b, c] {
                    for x in p {
                        out.extend((x as f32).to_le_bytes())
                    }
                }
                out.extend([0u8; 2])
            }
        }
        _ => return Err("expected STL or OBJ".into()),
    }
    Ok(out)
}
