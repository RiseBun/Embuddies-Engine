//! Indexed solids for runtime authoring. Counter-clockwise winding, metres.
use crate::sweep::Mesh;
use std::collections::HashMap;
type V = [f64; 3];
pub(crate) fn cross([x, y, z]: V, [a, b, c]: V) -> V {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
pub(crate) fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
pub(crate) fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Revolve a bottom-to-top (radius,z) profile with both ends on the axis.
pub fn lathe(profile: &[[f64; 2]], sectors: usize) -> Result<Mesh, String> {
    if !(3..=512).contains(&sectors)
        || !(3..=256).contains(&profile.len())
        || profile[0][0] != 0.
        || profile.last().unwrap()[0] != 0.
        || profile[1..profile.len() - 1].iter().any(|p| p[0] <= 0.)
        || !profile.iter().flatten().all(|x| x.is_finite())
    {
        return Err("invalid revolution profile".into());
    }
    let mut points = vec![[0., 0., profile[0][1]]];
    let mut faces = vec![];
    for (ring, &[r, z]) in profile[1..profile.len() - 1].iter().enumerate() {
        let start = points.len();
        for i in 0..sectors {
            let (s, c) = (std::f64::consts::TAU * i as f64 / sectors as f64).sin_cos();
            points.push([r * c, r * s, z]);
            let a = start + i;
            let b = start + (i + 1) % sectors;
            if ring == 0 {
                faces.push([0, b, a]);
            } else {
                faces.extend([[a - sectors, b - sectors, b], [a - sectors, b, a]])
            }
        }
    }
    let pole = points.len();
    points.push([0., 0., profile.last().unwrap()[1]]);
    for i in 0..sectors {
        faces.push([pole - sectors + i, pole - sectors + (i + 1) % sectors, pole]);
    }
    Ok((points, faces))
}
pub fn primitive(kind: &str, size: V) -> Result<Mesh, String> {
    if size.iter().any(|x| !x.is_finite() || *x <= 0.) {
        return Err("invalid dimensions".into());
    }
    let [x, y, z] = size.map(|v| v * 0.5);
    match kind {
        "box" => Ok((
            vec![
                [-x, -y, -z],
                [x, -y, -z],
                [x, y, -z],
                [-x, y, -z],
                [-x, -y, z],
                [x, -y, z],
                [x, y, z],
                [-x, y, z],
            ],
            vec![
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ],
        )),
        "cylinder" => lathe(&[[0., -z], [x, -z], [x, z], [0., z]], 48),
        "sphere" => {
            let mut p = vec![[0., -x]];
            for i in 1..24 {
                let (s, c) = (std::f64::consts::PI * i as f64 / 24.).sin_cos();
                p.push([x * s, -x * c]);
            }
            p.push([0., x]);
            lathe(&p, 48)
        }
        _ => Err("unknown solid".into()),
    }
}
/// Require a positively oriented, closed triangle surface with paired edges.
/// This topological check does not detect all self-intersections.
pub fn transform((mut v, f): Mesh, scale: V, q: [f64; 4], pos: V) -> Result<Mesh, String> {
    if v.len() < 4
        || f.len() < 4
        || !scale.iter().all(|x| x.is_finite() && *x > 0.)
        || !q.iter().all(|x| x.is_finite())
        || (q.iter().map(|x| x * x).sum::<f64>() - 1.).abs() > 1e-5
    {
        return Err("invalid mesh transform".into());
    }
    let [w, x, y, z] = q;
    let u = [x, y, z];
    for p in &mut v {
        let a = std::array::from_fn(|i| p[i] * scale[i]);
        let t = cross(u, a);
        let b = cross(u, t);
        *p = std::array::from_fn(|i| a[i] + 2. * (w * t[i] + b[i]) + pos[i]);
        if !p.iter().all(|x| x.is_finite()) {
            return Err("invalid vertex".into());
        }
    }
    let mut edges = HashMap::new();
    let mut volume = 0.;
    for &[a, b, c] in &f {
        if a.max(b).max(c) >= v.len() {
            return Err("invalid triangle index".into());
        }
        let normal = cross(sub(v[b], v[a]), sub(v[c], v[a]));
        if dot(normal, normal) <= 1e-32 {
            return Err("degenerate triangle".into());
        }
        volume += dot(sub(v[a], v[0]), normal);
        for (i, j) in [(a, b), (b, c), (c, a)] {
            let entry = edges.entry((i.min(j), i.max(j))).or_insert(0u8);
            let bit = if i < j { 1 } else { 2 };
            if *entry & bit != 0 {
                return Err("non-manifold or inconsistent winding".into());
            }
            *entry |= bit;
        }
    }
    if !volume.is_finite() || volume <= 0. || edges.values().any(|&b| b != 3) {
        return Err("open or inverted mesh".into());
    }
    Ok((v, f))
}

/// Signed tetrahedron integration relative to a mesh vertex, at unit density.
/// Input must be a closed, consistently oriented surface.
pub fn moments(mesh: Mesh) -> Result<(f64, V, [V; 3]), String> {
    let (v, faces) = transform(mesh, [1.; 3], [1., 0., 0., 0.], [0.; 3])?;
    let origin = v[0];
    let mut volume = 0.;
    let mut com = [0.; 3];
    let mut second = [[0.; 3]; 3];
    for face in faces {
        let [a, b, c] = face.map(|i| sub(v[i], origin));
        let m = dot(a, cross(b, c)) / 6.;
        volume += m;
        let sum: V = std::array::from_fn(|i| a[i] + b[i] + c[i]);
        for i in 0..3 {
            com[i] += m * sum[i] / 4.;
            for j in 0..3 {
                second[i][j] +=
                    m * (sum[i] * sum[j] + a[i] * a[j] + b[i] * b[j] + c[i] * c[j]) / 20.;
            }
        }
    }
    let com = com.map(|x| x / volume);
    for i in 0..3 {
        for j in 0..3 {
            second[i][j] -= volume * com[i] * com[j]
        }
    }
    let tr = second[0][0] + second[1][1] + second[2][2];
    let tensor = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if i == j {
                tr - second[i][j]
            } else {
                -second[i][j]
            }
        })
    });
    Ok((volume, std::array::from_fn(|i| origin[i] + com[i]), tensor))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn closed_and_indexed() {
        for k in ["box", "sphere", "cylinder"] {
            let mut mesh = primitive(k, [1.; 3]).unwrap();
            let bake = |m| transform(m, [1., 2., 3.], [1., 0., 0., 0.], [0.2, 0., 1.]);
            assert!(bake(mesh.clone()).is_ok());
            mesh.1.pop();
            assert!(bake(mesh).is_err());
        }
    }
    #[test]
    fn axis_rotation() {
        let s = 0.5_f64.sqrt();
        let (v, _) = transform(
            primitive("box", [2., 4., 1.]).unwrap(),
            [1.; 3],
            [s, 0., 0., s],
            [1., 1., 1.],
        )
        .unwrap();
        for (x, y) in v[0].iter().zip([3., 0., 0.5]) {
            assert!((x - y).abs() < 1e-12)
        }
    }
}
