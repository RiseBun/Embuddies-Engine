//! Body-frame mass, center of mass and inertia in SI units.
//! Parts are additive. Use a boolean union first for overlapping material.
use serde_json::Value;
use std::array::from_fn;
use std::f64::consts::PI;

type V = [f64; 3];
/// (mass in kg, center in m, inertia about the center in kg m²).
pub type Properties = (f64, V, [V; 3]);

fn positive(x: f64) -> Result<f64, String> {
    if x.is_finite() && x > 0. {
        Ok(x)
    } else {
        Err("expected finite positive mass, density or dimension".into())
    }
}

fn orientation(q: [f64; 4]) -> Result<[V; 3], String> {
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 1e-10 {
        return Err("invalid rotation".into());
    }
    let [w, x, y, z] = q.map(|a| a / norm);
    Ok([
        [
            1. - 2. * (y * y + z * z),
            2. * (x * y - z * w),
            2. * (x * z + y * w),
        ],
        [
            2. * (x * y + z * w),
            1. - 2. * (x * x + z * z),
            2. * (y * z - x * w),
        ],
        [
            2. * (x * z - y * w),
            2. * (y * z + x * w),
            1. - 2. * (x * x + y * y),
        ],
    ])
}

/// Weld measured inertia tensors, each in its local axes and specified at
/// its own center. Positions and orientations are relative to the body.
pub fn weld(pieces: Vec<(f64, V, [V; 3], [f64; 4])>) -> Result<Properties, String> {
    let mut rotated = Vec::with_capacity(pieces.len());
    for (mass, center, tensor, q) in pieces {
        positive(mass)?;
        let r = orientation(q)?;
        let mut t = [[0.; 3]; 3];
        for i in 0..3 {
            if tensor[i][i] <= 0. {
                return Err("non-positive diagonal inertia".into());
            }
            for j in 0..=i {
                if (tensor[i][j] - tensor[j][i]).abs() > 1e-9 {
                    return Err("asymmetric inertia".into());
                }
                let mut x = 0.;
                for k in 0..3 {
                    x += (0..3).map(|a| r[i][a] * tensor[a][k]).sum::<f64>() * r[j][k];
                }
                t[i][j] = x;
                t[j][i] = x;
            }
        }
        rotated.push((mass, center, t));
    }
    combine(rotated)
}

fn primitive(v: &Value, kind: &str, density: f64) -> Result<Properties, String> {
    let scalar = |k: &str| {
        v[k].as_f64()
            .ok_or_else(|| format!("invalid {k}"))
            .and_then(positive)
    };
    let scale = if v.get("scale").is_some() {
        scalar("scale")?
    } else {
        1.
    };
    let (volume, diag) = match kind {
        "box" => {
            let size: V = serde_json::from_value(v["size"].clone()).map_err(|e| e.to_string())?;
            let [x, y, z] = size.map(|d| d * scale);
            for d in [x, y, z] {
                positive(d)?;
            }
            (
                x * y * z,
                [
                    (y * y + z * z) / 12.,
                    (x * x + z * z) / 12.,
                    (x * x + y * y) / 12.,
                ],
            )
        }
        "sphere" => {
            let r = scale * scalar("radius")?;
            (4. * PI * r * r * r / 3., [0.4 * r * r; 3])
        }
        "cylinder" => {
            let r = scale * scalar("radius")?;
            let h = scale * scalar("height")?;
            let xy = r * r / 4. + h * h / 12.;
            (PI * r * r * h, [xy, xy, r * r / 2.])
        }
        _ => return Err("unknown primitive".into()),
    };
    let mass = positive(volume * density)?;
    let pos: V = match v.get("pos") {
        Some(p) => serde_json::from_value(p.clone()).map_err(|e| e.to_string())?,
        None => [0.; 3],
    };
    let q: [f64; 4] = match v.get("quat") {
        Some(q) => serde_json::from_value(q.clone()).map_err(|e| e.to_string())?,
        None => [1., 0., 0., 0.],
    };
    let r = orientation(q)?;
    let mut tensor = [[0.; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let val = (0..3).map(|k| mass * r[i][k] * diag[k] * r[j][k]).sum();
            tensor[i][j] = val;
            tensor[j][i] = val;
        }
    }
    Ok((mass, pos, tensor))
}

// Modified Rust port of mjCMesh::ComputeVolume, ComputeSurfaceArea and
// ComputeInertia (MuJoCo 3.3.1 user_mesh.cc). Copyright 2021 DeepMind
// Technologies Limited, Apache-2.0. See THIRD_PARTY.md.
fn mesh_properties(mesh: crate::sweep::Mesh, mode: &str) -> Result<Properties, String> {
    use crate::solid::{self, cross, dot, sub};
    match mode {
        "exact" => return solid::moments(mesh),
        "convex" => return solid::moments(crate::hull::hull(mesh.0)?),
        "legacy" | "shell" => {}
        _ => return Err("invalid mesh inertia mode".into()),
    }
    // recipe::build has already validated the closed indexed mesh.
    // Work around a nearby vertex to keep translations out of second moments.
    let (mut vertices, faces) = mesh;
    let origin = vertices[0];
    for p in &mut vertices {
        *p = sub(*p, origin);
    }
    let triangle = |f: [usize; 3]| f.map(|i| vertices[i]);
    let area = |[a, b, c]: [V; 3]| {
        let n = cross(sub(b, a), sub(c, a));
        0.5 * dot(n, n).sqrt()
    };
    let mut centroid = [0.; 3];
    let mut surface = 0.;
    for &f in &faces {
        let [a, b, c] = triangle(f);
        let weight = area([a, b, c]);
        surface += weight;
        for i in 0..3 {
            centroid[i] += weight * (a[i] + b[i] + c[i]) / 3.;
        }
    }
    positive(surface)?;
    centroid = centroid.map(|x| x / surface);
    let shell = mode == "shell";
    let volume = |[a, b, c]: [V; 3]| dot(a, cross(b, c)).abs() / 6.;
    let mut com = centroid;
    if !shell {
        let mut sum = [0.; 3];
        let mut mass = 0.;
        for &f in &faces {
            let points = triangle(f).map(|p| sub(p, centroid));
            let w = volume(points);
            mass += w;
            for p in points {
                for i in 0..3 {
                    sum[i] += p[i] * w / 4.;
                }
            }
        }
        positive(mass)?;
        com = from_fn(|i| centroid[i] + sum[i] / mass);
    }
    let mut weight = 0.;
    let mut second = [[0.; 3]; 3];
    for &f in &faces {
        let points = triangle(f).map(|p| sub(p, com));
        let w = if shell { area(points) } else { volume(points) };
        weight += w;
        let sum: V = from_fn(|i| points[0][i] + points[1][i] + points[2][i]);
        let factor = w / if shell { 12. } else { 20. };
        for i in 0..3 {
            for j in 0..3 {
                second[i][j] +=
                    factor * (sum[i] * sum[j] + points.iter().map(|p| p[i] * p[j]).sum::<f64>());
            }
        }
    }
    let tensor = from_fn(|i| {
        from_fn(|j| {
            if i == j {
                second[(i + 1) % 3][(i + 1) % 3] + second[(i + 2) % 3][(i + 2) % 3]
            } else {
                -second[i][j]
            }
        })
    });
    Ok((positive(weight)?, from_fn(|i| origin[i] + com[i]), tensor))
}

fn part(v: &Value) -> Result<Properties, String> {
    let density = match v.get("density") {
        None => 600.,
        Some(d) => positive(d.as_f64().ok_or("invalid density")?)?,
    };
    match v["kind"].as_str().ok_or("missing part kind")? {
        k @ ("box" | "sphere" | "cylinder") => primitive(v, k, density),
        _ => {
            let mesh = crate::recipe::build(v, 0, &mut 64)?;
            let (volume, com, tensor) = match v.get("mesh_inertia") {
                Some(mode) if v["kind"] == "mesh" => {
                    mesh_properties(mesh, mode.as_str().ok_or("expected mesh inertia name")?)?
                }
                Some(_) => return Err("mesh inertia requires a mesh".into()),
                None => crate::solid::moments(mesh)?,
            };
            Ok((
                positive(volume * density)?,
                com,
                tensor.map(|r| r.map(|x| x * density)),
            ))
        }
    }
}

/// Compute the center relative to the first part to avoid cancellation
/// when a small body is far from the frame origin.
pub fn compound(parts: &[Value]) -> Result<Properties, String> {
    if parts.is_empty() {
        return Err("missing link mass".into());
    }
    let pieces: Vec<_> = parts
        .iter()
        .enumerate()
        .map(|(i, v)| part(v).map_err(|e| format!("part {i}: {e}")))
        .collect::<Result<_, _>>()?;
    combine(pieces)
}

fn combine(pieces: Vec<Properties>) -> Result<Properties, String> {
    if pieces.is_empty() {
        return Err("missing link mass".into());
    }
    let total = positive(pieces.iter().map(|p| p.0).sum())?;
    let origin = pieces[0].1;
    let offset: V = from_fn(|i| {
        pieces
            .iter()
            .map(|(m, p, _)| m * (p[i] - origin[i]))
            .sum::<f64>()
            / total
    });
    let center: V = from_fn(|i| origin[i] + offset[i]);
    let mut inertia = [[0.; 3]; 3];
    for (mass, p, tensor) in pieces {
        let d: V = from_fn(|i| (p[i] - origin[i]) - offset[i]);
        for i in 0..3 {
            for j in 0..=i {
                let shift = if i == j {
                    let a = d[(i + 1) % 3];
                    let b = d[(i + 2) % 3];
                    a * a + b * b
                } else {
                    -d[i] * d[j]
                };
                inertia[i][j] += tensor[i][j] + mass * shift;
                inertia[j][i] = inertia[i][j];
            }
        }
    }
    if !center
        .iter()
        .chain(inertia.iter().flatten())
        .all(|x| x.is_finite())
        || (0..3).any(|i| inertia[i][i] <= 0.)
    {
        return Err("invalid mass properties".into());
    }
    Ok((total, center, inertia))
}

/// Accept a part array or a body with a parts array. Ignores measured
/// inertia overrides because this operation evaluates the geometry itself.
pub fn from_json(raw: &[u8]) -> Result<Properties, String> {
    let value: Value = serde_json::from_slice(raw).map_err(|e| e.to_string())?;
    let parts = value
        .get("parts")
        .unwrap_or(&value)
        .as_array()
        .ok_or("expected body or parts array")?;
    compound(parts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sphere_and_cylinder_are_analytic() {
        let (mass, c, i) =
            compound(&[json!({"kind":"sphere","radius":0.5,"scale":2,"density":3})]).unwrap();
        assert!((mass - 4. * PI).abs() < 1e-12);
        assert_eq!(c, [0.; 3]);
        assert!((i[2][2] - 0.4 * mass).abs() < 1e-12);
        let (mass, _, i) =
            compound(&[json!({"kind":"cylinder","radius":1,"height":2,"density":2})]).unwrap();
        assert!((mass - 4. * PI).abs() < 1e-12);
        assert!((i[0][0] - mass * 7. / 12.).abs() < 1e-12);
        assert!((i[2][2] - mass / 2.).abs() < 1e-12);
    }

    #[test]
    fn rotated_primitive_and_weld_agree() {
        let q = [(PI / 8.).cos(), 0., 0., (PI / 8.).sin()];
        let a = compound(&[json!({"kind":"box","size":[1,2,3],"density":2,"quat":q})]).unwrap();
        let b = weld(vec![(
            12.,
            [0.; 3],
            [[13., 0., 0.], [0., 10., 0.], [0., 0., 5.]],
            q,
        )])
        .unwrap();
        assert!((a.2[0][1] - 1.5).abs() < 1e-12);
        for i in 0..3 {
            for j in 0..3 {
                assert!((a.2[i][j] - b.2[i][j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn parallel_axes_and_translated_compound() {
        let boxes = |x: f64| {
            compound(&[
                json!({"kind":"box","size":[1,1,1],"density":1,"pos":[x,0,0]}),
                json!({"kind":"box","size":[1,1,1],"density":3,"pos":[x+2.,2,0]}),
            ])
            .unwrap()
        };
        let (m, c, t) = boxes(0.);
        assert_eq!(m, 4.);
        assert_eq!(c, [1.5, 1.5, 0.]);
        assert!((t[0][1] + 3.).abs() < 1e-12);
        assert!((t[2][2] - 6. - 4. / 6.).abs() < 1e-12);
        assert_eq!(t, boxes(1e10).2);
    }

    #[test]
    fn evaluate_hollow_geometry() {
        let shape = json!({"kind":"difference","density":2,"operands":[
            {"kind":"box","size":[2,2,2]},
            {"kind":"box","size":[1,1,3]}]});
        let (m, c, t) = compound(&[shape]).unwrap();
        assert!((m - 12.).abs() < 1e-10);
        assert!(c.iter().all(|x| x.abs() < 1e-12));
        assert!((t[2][2] - 10.).abs() < 1e-10);
    }

    #[test]
    fn invalid_mass_inputs_fail() {
        for part in [
            json!({"kind":"box","size":[0,1,1]}),
            json!({"kind":"cylinder","radius":1}),
            json!({"kind":"sphere","radius":1,"density":-1}),
            json!({"kind":"sphere","radius":1,"quat":[0,0,0,0]}),
            json!({"kind":"sphere","radius":1e150}),
        ] {
            assert!(compound(&[part]).is_err());
        }
        assert!(compound(&[]).is_err());
        assert!(weld(vec![]).is_err());
    }
}
