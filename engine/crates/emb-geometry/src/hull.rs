//! Deterministic 3D incremental convex hull with per-face conflict lists.
//! Only collision geometry is reduced. Original vertex coordinates are retained.
use crate::solid::{cross, dot, sub};
use crate::sweep::Mesh;
use std::collections::BTreeMap;
type V = [f64; 3];
const EPS: f64 = 1e-11;
struct Face {
    ids: [usize; 3],
    n: V,
    origin: V,
    outside: Vec<usize>,
}
impl Face {
    fn create(mut ids: [usize; 3], points: &[V], center: V) -> Result<Self, String> {
        let [a, b, c] = ids.map(|i| points[i]);
        let mut n = cross(sub(b, a), sub(c, a));
        let len = dot(n, n).sqrt();
        if len < EPS * EPS {
            return Err("ill-conditioned hull edge".into());
        }
        n = n.map(|x| x / len);
        if dot(n, sub(center, a)) > 0. {
            ids.swap(1, 2);
            n = n.map(|v| -v)
        }
        Ok(Self {
            ids,
            n,
            origin: a,
            outside: vec![],
        })
    }
    fn distance(&self, p: V) -> f64 {
        dot(self.n, sub(p, self.origin))
    }
}
fn assign(id: usize, p: V, faces: &mut [Face], tolerance: f64) {
    if let Some(f) = faces.iter_mut().find(|f| f.distance(p) > tolerance) {
        f.outside.push(id)
    }
}
pub fn hull(vertices: Vec<V>) -> Result<Mesh, String> {
    with_tolerance(vertices, EPS)
}
pub(crate) fn with_tolerance(mut vertices: Vec<V>, tolerance: f64) -> Result<Mesh, String> {
    if !(4..=300_000).contains(&vertices.len()) || vertices.iter().flatten().any(|x| !x.is_finite())
    {
        return Err("expected 4..300000 finite points".into());
    }
    vertices.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    vertices.dedup();
    let origin = vertices[0];
    let scale = vertices
        .iter()
        .map(|&p| sub(p, origin))
        .flatten()
        .map(f64::abs)
        .fold(0., f64::max);
    if vertices.len() < 4 || scale <= 0. || !scale.is_finite() {
        return Err("degenerate point set".into());
    }
    let points: Vec<V> = vertices
        .iter()
        .map(|&p| sub(p, origin).map(|v| v / scale))
        .collect();
    let far = |measure: &dyn Fn(V) -> f64| {
        (0..points.len())
            .max_by(|&a, &b| measure(points[a]).total_cmp(&measure(points[b])))
            .unwrap()
    };
    let a = 0;
    let b = far(&|p| dot(p, p));
    let c = far(&|p| {
        let n = cross(points[b], p);
        dot(n, n)
    });
    let n = cross(points[b], points[c]);
    let d = far(&|p| dot(n, p).abs());
    if dot(n, points[d]).abs() <= EPS * dot(n, n).sqrt() {
        return Err("coplanar collision hull".into());
    }
    let mid = std::array::from_fn(|k| (points[b][k] + points[c][k] + points[d][k]) * 0.25);
    let mut faces = vec![];
    for tri in [[a, b, c], [a, b, d], [a, c, d], [b, c, d]] {
        faces.push(Face::create(tri, &points, mid)?)
    }
    for (i, &p) in points.iter().enumerate() {
        assign(i, p, &mut faces, tolerance)
    }
    // Every removed face contributes its orphaned points to the new horizon.
    // Bound work on noisy scans, never silently truncate the hull.
    let mut iterations = 0;
    while let Some(seed) = faces.iter().find(|f| !f.outside.is_empty()) {
        let eye = *seed
            .outside
            .iter()
            .max_by(|&&i, &&j| {
                seed.distance(points[i])
                    .total_cmp(&seed.distance(points[j]))
            })
            .unwrap();
        let mut border = BTreeMap::new();
        let mut candidates = vec![];
        faces.retain_mut(|face| {
            if face.distance(points[eye]) <= tolerance * 0.1 {
                return true;
            }
            candidates.append(&mut face.outside);
            let [i, j, k] = face.ids;
            for edge in [(i, j), (j, k), (k, i)] {
                if border.remove(&(edge.1, edge.0)).is_none() {
                    border.insert(edge, ());
                }
            }
            false
        });
        if border.len() < 3 {
            return Err("invalid hull horizon".into());
        }
        let start = faces.len();
        for &(i, j) in border.keys() {
            faces.push(Face::create([i, j, eye], &points, mid)?)
        }
        iterations += 1;
        if faces.len() > 1020 || iterations > 4096 {
            return Err("collision hull exceeds 512 vertices; simplify the asset".into());
        }
        for i in candidates {
            if i != eye {
                assign(i, points[i], &mut faces[start..], tolerance)
            }
        }
    }
    let mut used = vec![usize::MAX; points.len()];
    for f in &faces {
        for i in f.ids {
            used[i] = 0
        }
    }
    let mut out = vec![];
    for (i, v) in used.iter_mut().enumerate() {
        if *v == 0 {
            *v = out.len();
            out.push(vertices[i])
        }
    }
    let triangles = faces.iter().map(|f| f.ids.map(|j| used[j])).collect();
    crate::solid::transform((out, triangles), [1.; 3], [1., 0., 0., 0.], [0.; 3])
}
