// Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Adapted from engine_collision_gjk.c and engine_collision_convex.c.
// Discrete support maps. Small simplices use exhaustive barycentric projection.
use super::*;
#[derive(Copy, Clone)]
struct Vertex {
    p: V,
    mid: V,
}
fn extreme(points: &[V], d: V) -> V {
    let mut best = points[0];
    for &x in &points[1..] {
        if dot(&x, &d) > dot(&best, &d) {
            best = x
        }
    }
    best
}
fn support(a: &[V], b: &[V], d: V) -> Vertex {
    let x = extreme(a, d);
    let y = extreme(b, scale(d, -1.));
    Vertex {
        p: sub(x, y),
        mid: scale(add(x, y), 0.5),
    }
}
fn closest(v: &[Vertex]) -> (V, Vec<Vertex>) {
    let mut best = f64::INFINITY;
    let mut x = [0.; 3];
    let mut active = vec![];
    for mask in 1..1usize << v.len() {
        let pts: Vec<_> = v
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, p)| *p)
            .collect();
        let a = pts[0].p;
        let edges: Vec<_> = pts[1..].iter().map(|p| sub(p.p, a)).collect();
        let mat = edges
            .iter()
            .map(|p| edges.iter().map(|q| dot(p, q)).collect())
            .collect();
        let Ok(w) = solve(mat, edges.iter().map(|p| -dot(p, &a)).collect()) else {
            continue;
        };
        if w.iter().any(|l| *l < 0.) || w.iter().sum::<f64>() > 1. {
            continue;
        }
        let y = edges
            .iter()
            .zip(w)
            .fold(a, |s, (&e, t)| add(s, scale(e, t)));
        if dot(&y, &y) < best {
            best = dot(&y, &y);
            x = y;
            active = pts
        }
    }
    (x, active)
}
struct Face {
    ix: [usize; 3],
    normal: V,
    h: f64,
}
fn face(v: &[Vertex], mut ix: [usize; 3], inside: V) -> Option<Face> {
    let [a, b, c] = ix.map(|i| v[i].p);
    let mut normal = cross(sub(b, a), sub(c, a));
    if normalize(&mut normal) < 1e-15 {
        return None;
    }
    if dot(&normal, &sub(inside, a)) > 0. {
        ix.swap(1, 2);
        normal = scale(normal, -1.)
    }
    Some(Face {
        ix,
        normal,
        h: dot(&normal, &a),
    })
}
fn epa(a: &[V], b: &[V], mut v: Vec<Vertex>) -> R<Vec<Hit>> {
    // Inflate a lower-dimensional simplex using orthogonal support directions.
    while v.len() < 4 {
        let mut best = None;
        let mut score = 0.;
        for i in 0..3 {
            for sign in [-1., 1.] {
                let d = match v.len() {
                    1 => unit(i),
                    2 => cross(sub(v[1].p, v[0].p), unit(i)),
                    _ => cross(sub(v[1].p, v[0].p), sub(v[2].p, v[0].p)),
                };
                let mut d = scale(d, sign);
                if normalize(&mut d) < 1e-15 {
                    continue;
                }
                let pt = support(a, b, d);
                let s = dot(&sub(pt.p, v[0].p), &d).abs();
                if s > score {
                    score = s;
                    best = Some(pt)
                }
            }
        }
        v.push(best.ok_or("degenerate convex simplex")?)
    }
    let inside = scale(v.iter().fold([0.; 3], |s, x| add(s, x.p)), 0.25);
    let mut faces: Vec<_> = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
        .into_iter()
        .filter_map(|ix| face(&v, ix, inside))
        .collect();
    for _ in 0..128 {
        let f = faces
            .iter()
            .min_by(|a, b| a.h.total_cmp(&b.h))
            .ok_or("empty EPA hull")?;
        let n = f.normal;
        let p = support(a, b, n);
        if dot(&p.p, &n) - f.h <= 1e-12 {
            if f.h < 0. {
                return Ok(vec![]);
            }
            // Coplanar triangles may share a supporting plane. Use the triangle
            // containing the orthogonal projection to reconstruct the witnesses.
            for t in &faces {
                if (t.h - f.h).abs() > 1e-11 || dot(&t.normal, &n) < 1. - 1e-10 {
                    continue;
                }
                let [x, y, z] = t.ix.map(|i| v[i]);
                let e = sub(y.p, x.p);
                let g = sub(z.p, x.p);
                let r = sub(scale(n, f.h), x.p);
                let det = dot(&cross(e, g), &n);
                if det.abs() < 1e-15 {
                    continue;
                }
                let u = dot(&cross(r, g), &n) / det;
                let w = dot(&cross(e, r), &n) / det;
                if u.min(w).min(1. - u - w) < -1e-9 {
                    continue;
                }
                let point = add(
                    scale(x.mid, 1. - u - w),
                    add(scale(y.mid, u), scale(z.mid, w)),
                );
                return Ok(vec![Hit {
                    normal: n,
                    point,
                    gap: -f.h,
                    tangent: None,
                }]);
            }
            return Err("EPA witness outside supporting face");
        }
        let mut edges = vec![];
        faces.retain(|t| {
            if dot(&t.normal, &p.p) - t.h <= 1e-14 {
                return true;
            }
            let [x, y, z] = t.ix;
            for (i, j) in [(x, y), (y, z), (z, x)] {
                if let Some(k) = edges.iter().position(|e| *e == (j, i)) {
                    edges.swap_remove(k);
                } else {
                    edges.push((i, j))
                }
            }
            false
        });
        let k = v.len();
        v.push(p);
        faces.extend(
            edges
                .into_iter()
                .filter_map(|(i, j)| face(&v, [i, j, k], inside)),
        );
    }
    Err("EPA did not converge")
}
pub(super) fn collide(a: &[V], b: &[V]) -> R<Vec<Hit>> {
    let mut d = sub(b[0], a[0]);
    if normalize(&mut d) < 1e-15 {
        d = unit(0)
    }
    let mut v: Vec<Vertex> = vec![];
    for _ in 0..128 {
        let p = support(a, b, d);
        if dot(&p.p, &d) < 0. {
            return Ok(vec![]);
        }
        if v.iter().any(|q| q.p == p.p) {
            return Err("GJK stalled");
        }
        v.push(p);
        let (x, active) = closest(&v);
        v = active;
        if dot(&x, &x) <= 1e-24 || v.len() == 4 {
            return epa(a, b, v);
        }
        d = scale(x, -1.);
        normalize(&mut d);
    }
    Err("GJK did not converge")
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cubes() {
        let points = |offset: V| {
            (0..8)
                .map(|i| {
                    add(
                        offset,
                        from_fn(|k| if i & (1 << k) == 0 { -0.5 } else { 0.5 }),
                    )
                })
                .collect::<Vec<_>>()
        };
        let a = points([0.; 3]);
        for k in 0..3 {
            for t in [-1.1, -0.93, 0.8, 1.2] {
                let b = points(scale(unit(k), t));
                let h = collide(&a, &b).unwrap();
                if t.abs() > 1. {
                    assert!(h.is_empty())
                } else {
                    assert!((h[0].gap + 1. - t.abs()).abs() < 1e-12);
                    assert_eq!(h[0].normal[k], t.signum())
                }
            }
        }
    }
}
