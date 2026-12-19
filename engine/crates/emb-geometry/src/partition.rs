//! Bounded plane arrangement for closed polyhedra. Only used at scene compile time.
pub mod csg;
pub(crate) mod bevel;
use crate::{solid, sweep::Mesh};
type V = [f64; 3];
type Cell = Vec<Vec<V>>;
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn scale(a: V, t: f64) -> V {
    a.map(|x| x * t)
}
fn dot(a: V, b: V) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn cross([x, y, z]: V, [a, b, c]: V) -> V {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
fn norm(a: V) -> f64 {
    dot(a, a).sqrt()
}
fn mean(v: &[V]) -> V {
    std::array::from_fn(|i| v.iter().map(|p| p[i]).sum::<f64>() / v.len() as f64)
}
fn insert(v: &mut Vec<V>, p: V, eps: f64) -> usize {
    if let Some(i) = v.iter().position(|&q| norm(sub(p, q)) <= eps) {
        return i;
    }
    v.push(p);
    v.len() - 1
}
fn clip(cell: &Cell, n: V, h: f64, eps: f64) -> Cell {
    let mut out = vec![];
    let mut cap = vec![];
    for poly in cell {
        let mut face = vec![];
        for (&a, &b) in poly.iter().zip(poly.iter().cycle().skip(1)) {
            let x = dot(a, n) - h;
            let y = dot(b, n) - h;
            if x <= eps {
                face.push(a)
            }
            if x.abs() <= eps {
                insert(&mut cap, a, eps);
            }
            if (x > eps && y < -eps) || (x < -eps && y > eps) {
                let p = sub(a, scale(sub(a, b), x / (x - y)));
                face.push(p);
                insert(&mut cap, p, eps);
            }
        }
        if face.len() >= 3 {
            out.push(face)
        }
    }
    if cap.len() >= 3 {
        let c = mean(&cap);
        let u = sub(cap[0], c);
        let v = cross(n, u);
        let angle = |p: &V| dot(sub(*p, c), v).atan2(dot(sub(*p, c), u));
        cap.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
        out.push(cap);
    }
    out
}
fn inside(p: V, (v, f): &Mesh) -> bool {
    let angle: f64 = f
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| sub(v[i], p));
            let [x, y, z] = [a, b, c].map(norm);
            dot(a, cross(b, c)).atan2(x * y * z + dot(a, b) * z + dot(b, c) * x + dot(c, a) * y)
        })
        .sum();
    angle.abs() > std::f64::consts::PI
}
fn triangulate(cell: Cell, eps: f64) -> Mesh {
    let mut v = vec![];
    let mut f = vec![];
    let center = mean(&cell.iter().map(|p| mean(p)).collect::<Vec<_>>());
    for poly in cell {
        let ids: Vec<_> = poly.into_iter().map(|p| insert(&mut v, p, eps)).collect();
        for edge in ids[1..].windows(2) {
            let [a, b, c] = [ids[0], edge[0], edge[1]];
            let n = cross(sub(v[b], v[a]), sub(v[c], v[a]));
            f.push(if dot(n, sub(v[a], center)) > 0. {
                [a, b, c]
            } else {
                [a, c, b]
            });
        }
    }
    (v, f)
}
// For many concave faces, splitting every cell by infinite planes would
// create quadratically many redundant wedges around a circular bore.
// Propagate only boundary polygons crossing each child's interior.
fn selective(root: Cell, (v, f): &Mesh, eps: f64) -> Result<Vec<Cell>, String> {
    let mut out = vec![];
    let faces: Cell = f.iter().map(|t| t.map(|i| v[i]).to_vec()).collect();
    let mut pending = vec![(root, faces)];
    while let Some((cell, mut boundary)) = pending.pop() {
        let mut split = false;
        while let Some(poly) = boundary.pop() {
            let mut normal = [0.; 3];
            for edge in poly[1..].windows(2) {
                let a = cross(sub(edge[0], poly[0]), sub(edge[1], poly[0]));
                if norm(a) > norm(normal) {
                    normal = a
                }
            }
            if norm(normal) <= eps * eps {
                continue;
            }
            let n = scale(normal, 1. / norm(normal));
            let h = dot(n, poly[0]);
            let mut neg = false;
            let mut pos = false;
            for &p in cell.iter().flatten() {
                let d = dot(p, n) - h;
                neg |= d < -eps;
                pos |= d > eps
            }
            if !neg || !pos {
                continue;
            }
            for k in [-1., 1.] {
                let axis = scale(n, k);
                let child = clip(&cell, axis, k * h, eps);
                let mut pieces = vec![];
                for face in &boundary {
                    let mut part = vec![];
                    for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                        let x = dot(axis, a) - k * h;
                        let y = dot(axis, b) - k * h;
                        if x <= eps {
                            part.push(a)
                        }
                        if (x > eps && y < -eps) || (y > eps && x < -eps) {
                            part.push(sub(a, scale(sub(a, b), x / (x - y))))
                        }
                    }
                    if part.len() >= 3 {
                        pieces.push(part)
                    }
                }
                pending.push((child, pieces));
            }
            split = true;
            break;
        }
        if !split {
            out.push(cell)
        }
        if out.len() + pending.len() > 1024 {
            return Err("collision split budget exceeded".into());
        }
    }
    Ok(out)
}
pub fn decompose(mesh: Mesh) -> Result<Vec<Mesh>, String> {
    const LIMIT: &str =
        "collision partition budget exceeded: simplify the mesh or supply compound parts";
    if mesh.0.len() > 4096 || mesh.1.len() > 8192 {
        return Err(LIMIT.into());
    }
    let mesh = solid::transform(mesh, [1.; 3], [1., 0., 0., 0.], [0.; 3])?;
    let (v, f) = &mesh;
    let mut lo = v[0];
    let mut hi = lo;
    for p in v {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let eps = norm(sub(hi, lo)) * 1e-10;
    let mut support = vec![];
    let mut cuts = vec![];
    for &[a, b, c] in f {
        let n = cross(sub(v[b], v[a]), sub(v[c], v[a]));
        if norm(n) <= eps * eps {
            return Err("degenerate partition triangle".into());
        }
        let n = scale(n, 1. / norm(n));
        let h = dot(n, v[a]);
        if support
            .iter()
            .chain(&cuts)
            .any(|&(m, k): &(V, f64)| norm(sub(m, n)) < 1e-10 && (k - h).abs() <= eps)
        {
            continue;
        }
        if v.iter().any(|&p| dot(p, n) > h + eps) {
            cuts.push((n, h))
        } else {
            support.push((n, h))
        }
        if cuts.len() > 128 || support.len() > 1020 {
            return Err(LIMIT.into());
        }
    }
    if cuts.is_empty() && v.len() <= 512 {
        return Ok(vec![mesh]);
    }
    let mut bounds = vec![];
    for axis in 0..3 {
        for side in [lo, hi] {
            bounds.push(
                [[lo, lo], [lo, hi], [hi, hi], [hi, lo]]
                    .map(|[a, b]| {
                        let mut p = side;
                        let j = (axis + 1) % 3;
                        let k = (axis + 2) % 3;
                        p[j] = a[j];
                        p[k] = b[k];
                        p
                    })
                    .to_vec(),
            );
        }
    }
    let mut cells = vec![bounds];
    let count = support.len();
    let adaptive = cuts.len() > 12;
    if adaptive {
        cuts.clear()
    }
    for (idx, (n, h)) in support.into_iter().chain(cuts).enumerate() {
        let mut next = vec![];
        for cell in cells {
            let mut neg = false;
            let mut pos = false;
            for &p in cell.iter().flatten() {
                let d = dot(p, n) - h;
                neg |= d < -eps;
                pos |= d > eps;
            }
            match (neg, pos) {
                (true, true) => {
                    next.push(clip(&cell, n, h, eps));
                    if idx >= count {
                        next.push(clip(&cell, scale(n, -1.), -h, eps));
                    }
                }
                (true, false) => next.push(cell),
                (false, true) if idx >= count => next.push(cell),
                _ => {}
            }
            if next.len() > 1024 {
                return Err(LIMIT.into());
            }
        }
        cells = next;
    }
    let mut out = vec![];
    let mut total = 0.;
    if adaptive && !cells.is_empty() {
        cells = selective(cells.remove(0), &mesh, eps)?
    }
    for cell in cells {
        let part = triangulate(cell, eps);
        if part.0.len() < 4 || !inside(mean(&part.0), &mesh) {
            continue;
        }
        if part.0.len() > 512 || out.len() >= 128 {
            return Err(LIMIT.into());
        }
        total += solid::moments(part.clone())?.0;
        out.push(part);
    }
    let volume = solid::moments(mesh)?.0;
    if out.is_empty() || !total.is_finite() || (total - volume).abs() > 1e-7 * volume {
        return Err("collision partition volume mismatch".into());
    }
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hollow_shell() {
        let mut outer = solid::primitive("box", [2.; 3]).unwrap();
        let (v, f) = solid::primitive("box", [1.; 3]).unwrap();
        let k = outer.0.len();
        outer.0.extend(v);
        outer
            .1
            .extend(f.into_iter().map(|[a, b, c]| [a + k, c + k, b + k]));
        let parts = decompose(outer).unwrap();
        assert_eq!(parts.len(), 26);
        let volume: f64 = parts
            .into_iter()
            .map(|m| solid::moments(m).unwrap().0)
            .sum();
        assert!((volume - 7.).abs() < 1e-9);
    }
}
