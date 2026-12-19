//! Bounded polyhedral CSG. Planar cells share all cuts, so matching interior
//! facets can be cancelled before triangulation, including coplanar overlaps.
use super::{clip, cross, dot, inside, mean, norm, scale, sub, Cell, V};
use crate::{solid, sweep::Mesh};
use std::collections::BTreeMap;
const LIMIT: &str = "CSG plane or fragment budget exceeded";
fn bounds(lo: V, hi: V) -> Cell {
    let mut faces = Vec::new();
    for i in 0..3 {
        for side in [lo, hi] {
            faces.push(
                [[lo, lo], [lo, hi], [hi, hi], [hi, lo]]
                    .map(|[a, b]| {
                        let mut p = side;
                        let j = (i + 1) % 3;
                        let k = (i + 2) % 3;
                        p[j] = a[j];
                        p[k] = b[k];
                        p
                    })
                    .to_vec(),
            )
        }
    }
    faces
}
#[derive(Default)]
struct Weld {
    points: Vec<V>,
    map: BTreeMap<[i64; 3], usize>,
}
impl Weld {
    fn vertex(&mut self, p: V, lo: V, eps: f64) -> usize {
        let key = sub(p, lo).map(|x| (x / eps).floor() as i64);
        for i in -1..=1 {
            for j in -1..=1 {
                for k in -1..=1 {
                    if let Some(&id) = self.map.get(&[key[0] + i, key[1] + j, key[2] + k]) {
                        if norm(sub(p, self.points[id])) <= eps * 1.74 {
                            return id;
                        }
                    }
                }
            }
        }
        let id = self.points.len();
        self.points.push(p);
        self.map.insert(key, id);
        id
    }
}
pub fn combine(kind: &str, inputs: Vec<Mesh>) -> Result<Mesh, String> {
    if !(2..=16).contains(&inputs.len()) || !matches!(kind, "union" | "difference" | "intersection")
    {
        return Err("expected 2..16 solid operands and a boolean operation".into());
    }
    if inputs.iter().map(|m| m.1.len()).sum::<usize>() > 8192 {
        return Err(LIMIT.into());
    }
    let inputs = inputs
        .into_iter()
        .map(|m| solid::transform(m, [1.; 3], [1., 0., 0., 0.], [0.; 3]))
        .collect::<Result<Vec<_>, _>>()?;
    let mut lo = inputs[0].0[0];
    let mut hi = lo;
    for (v, _) in &inputs {
        for p in v {
            for j in 0..3 {
                lo[j] = lo[j].min(p[j]);
                hi[j] = hi[j].max(p[j]);
            }
        }
        if kind != "union" {
            break;
        }
    }
    let eps = norm(sub(hi, lo)) * 1e-10;
    if !eps.is_finite() || eps <= 0. {
        return Err("invalid CSG extent".into());
    }
    let mut planes: Vec<(V, f64)> = vec![];
    for (v, f) in &inputs {
        for &[a, b, c] in f {
            let normal = cross(sub(v[b], v[a]), sub(v[c], v[a]));
            let n = scale(normal, 1. / norm(normal));
            let h = dot(n, v[a]);
            if planes.iter().any(|&(m, k)| {
                let sign = dot(m, n).signum();
                norm(sub(m, scale(n, sign))) < 1e-10 && (k - h * sign).abs() <= eps
            }) {
                continue;
            }
            planes.push((n, h));
            if planes.len() > 96 {
                return Err(LIMIT.into());
            }
        }
    }
    let mut cells = vec![bounds(lo, hi)];
    for (n, h) in planes {
        let mut next = vec![];
        for cell in cells {
            let mut neg = false;
            let mut pos = false;
            for &p in cell.iter().flatten() {
                let d = dot(p, n) - h;
                neg |= d < -eps;
                pos |= d > eps;
            }
            if neg && pos {
                next.push(clip(&cell, n, h, eps));
                next.push(clip(&cell, scale(n, -1.), -h, eps));
            } else {
                next.push(cell)
            }
            if next.len() > 4096 {
                return Err(LIMIT.into());
            }
        }
        cells = next;
    }
    if cells.len() * inputs.iter().map(|m| m.1.len()).sum::<usize>() > 4_000_000 {
        return Err(LIMIT.into());
    }
    let mut vertices = Weld::default();
    let mut faces = BTreeMap::new();
    let mut volume = 0.;
    for cell in cells {
        let center = mean(&cell.iter().map(|poly| mean(poly)).collect::<Vec<_>>());
        let contains = |m: &Mesh| inside(center, m);
        let keep = match kind {
            "union" => inputs.iter().any(contains),
            "intersection" => inputs.iter().all(contains),
            _ => contains(&inputs[0]) && !inputs[1..].iter().any(contains),
        };
        if !keep {
            continue;
        }
        for poly in cell {
            let mut ids: Vec<_> = poly.iter().map(|&p| vertices.vertex(p, lo, eps)).collect();
            let mut key = ids.clone();
            key.sort_unstable();
            if key.windows(2).any(|e| e[0] == e[1]) {
                return Err("CSG feature below tolerance".into());
            }
            let mut w = 0.;
            for ab in poly[1..].windows(2) {
                w += dot(
                    sub(poly[0], center),
                    cross(sub(ab[0], center), sub(ab[1], center)),
                );
            }
            volume += w.abs() / 6.;
            if w < 0. {
                ids.reverse()
            }
            if faces.remove(&key).is_none() {
                faces.insert(key, ids);
            }
        }
    }
    if faces.is_empty() {
        return Err("empty CSG result".into());
    }
    let mut remap = BTreeMap::new();
    let mut v = vec![];
    let mut f = vec![];
    for face in faces.into_values() {
        let ids: Vec<_> = face
            .iter()
            .map(|&i| {
                *remap.entry(i).or_insert_with(|| {
                    v.push(vertices.points[i]);
                    v.len() - 1
                })
            })
            .collect();
        for ab in ids[1..].windows(2) {
            f.push([ids[0], ab[0], ab[1]])
        }
    }
    if v.len() > 4096 || f.len() > 8192 {
        return Err(LIMIT.into());
    }
    let mesh = (v, f);
    let actual = solid::moments(mesh.clone())?.0;
    if !volume.is_finite() || (volume - actual).abs() > actual * 1e-7 {
        return Err("CSG volume mismatch".into());
    }
    Ok(mesh)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn cube(x: f64) -> Mesh {
        solid::transform(
            solid::primitive("box", [1.; 3]).unwrap(),
            [1.; 3],
            [1., 0., 0., 0.],
            [x, 0., 0.],
        )
        .unwrap()
    }
    #[test]
    fn overlaps() {
        for (op, x, expected) in [
            ("union", 0., 1.),
            ("union", 0.5, 1.5),
            ("union", 1., 2.),
            ("union", 2., 2.),
            ("difference", 0.5, 0.5),
            ("intersection", 0.5, 0.5),
        ] {
            let m = combine(op, vec![cube(0.), cube(x)]).unwrap();
            assert!((solid::moments(m).unwrap().0 - expected).abs() < 1e-10);
        }
        assert!(combine("intersection", vec![cube(0.), cube(1.)]).is_err());
        assert!(combine("difference", vec![cube(0.), cube(0.)]).is_err());
    }
    #[test]
    fn internal_void() {
        let m = combine(
            "difference",
            vec![cube(0.), solid::primitive("box", [0.5; 3]).unwrap()],
        )
        .unwrap();
        assert!((solid::moments(m).unwrap().0 - 0.875).abs() < 1e-10);
    }
}
