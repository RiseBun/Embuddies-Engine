//! Shared CPU and NVPTX intersection primitives.
use super::*;
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Triangle {
    pub(super) a: V,
    pub(super) u: V,
    pub(super) v: V,
    pub(super) n: [V; 3],
    pub(super) slot: usize,
}
impl Triangle {
    pub(super) fn hit(&self, o: V, d: V) -> Option<(f64, V)> {
        let p = cross(d, self.v);
        let det = dot(self.u, p);
        if det.abs() < 1e-16 {
            return None;
        }
        let t = sub(o, self.a);
        let x = dot(t, p) / det;
        if !(0.0..=1.).contains(&x) {
            return None;
        }
        let q = cross(t, self.u);
        let y = dot(d, q) / det;
        if y < 0. || x + y > 1. {
            return None;
        }
        let z = dot(self.v, q) / det;
        if z <= 1e-6 {
            return None;
        }
        let n = add(
            mul(self.n[0], 1. - x - y),
            add(mul(self.n[1], x), mul(self.n[2], y)),
        );
        let n = mul(n, 1. / root64(dot(n, n).max(1e-24)));
        Some((z, if dot(d, n) > 0. { mul(n, -1.) } else { n }))
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Node {
    pub(super) lo: V,
    pub(super) hi: V,
    pub(super) end: usize,
    pub(super) leaf: usize,
}
pub(super) fn traverse(
    nodes: &[Node],
    o: V,
    d: V,
    mut limit: f64,
    any: bool,
    mut hit: impl FnMut(usize) -> Option<(f64, V)>,
) -> Option<(usize, f64, V)> {
    let inv = d.map(|v| 1. / v);
    let mut best = None;
    let mut i = 0;
    'walk: while i < nodes.len() {
        let b = &nodes[i];
        let mut start = 0.0f64;
        let mut stop = limit;
        for k in 0..3 {
            if !inv[k].is_finite() {
                if o[k] < b.lo[k] || o[k] > b.hi[k] {
                    i = b.end;
                    continue 'walk;
                }
            } else {
                let a = (b.lo[k] - o[k]) * inv[k];
                let z = (b.hi[k] - o[k]) * inv[k];
                start = start.max(a.min(z));
                stop = stop.min(a.max(z));
                if start > stop {
                    i = b.end;
                    continue 'walk;
                }
            }
        }
        i += 1;
        let j = b.leaf;
        if j != usize::MAX {
            if let Some((t, n)) = hit(j) {
                if t < limit || (t == limit && best.is_some_and(|(p, _, _)| j < p)) {
                    best = Some((j, t, n));
                    limit = t;
                    if any {
                        return best;
                    }
                }
            }
        }
    }
    best
}
pub(super) fn intersect(s: &Shape, o: V, d: V) -> Option<(f64, V)> {
    let p = sub(o, s.p);
    if s.sphere {
        let a = dot(d, d);
        let b = dot(d, p);
        let c = dot(p, p) - s.half[0] * s.half[0];
        let disc = b * b - a * c;
        if disc < 0. {
            return None;
        }
        let mut t = (-b - root64(disc)) / a;
        if t <= 1e-7 {
            t = (-b + root64(disc)) / a;
        }
        return (t > 1e-7).then(|| (t, mul(add(p, mul(d, t)), 1. / s.half[0])));
    }
    let mut near = f64::NEG_INFINITY;
    let mut far = f64::INFINITY;
    let mut front = [0.; 3];
    let mut back = front;
    for i in 0..3 {
        let v = dot(s.r[i], d);
        let x = dot(s.r[i], p);
        let h = s.half[i];
        if v.abs() < 1e-14 {
            if x.abs() > h {
                return None;
            }
            continue;
        }
        let sign = v.signum();
        let a = (-sign * h - x) / v;
        let b = (sign * h - x) / v;
        if a > near {
            near = a;
            front = mul(s.r[i], -sign)
        }
        if b < far {
            far = b;
            back = mul(s.r[i], sign)
        }
        if far < near || far <= 1e-7 {
            return None;
        }
    }
    if s.hull.is_some() {
        return convex_ray(s, p, d);
    }
    Some(if near > 1e-7 {
        (near, front)
    } else {
        (far, back)
    })
}
fn convex_ray(s: &Shape, x: V, d: V) -> Option<(f64, V)> {
    let hull = s.hull.as_ref()?;
    let p = s.r.map(|e| dot(e, x));
    let v = s.r.map(|e| dot(e, d));
    if hull.cylinder {
        let r = s.half[0];
        let h = s.half[2];
        let mut t = f64::INFINITY;
        let mut n = [0.; 3];
        let a = v[0] * v[0] + v[1] * v[1];
        let b = p[0] * v[0] + p[1] * v[1];
        let disc = b * b - a * (p[0] * p[0] + p[1] * p[1] - r * r);
        if a > 1e-16 && disc >= 0. {
            for u in [(-b - root64(disc)) / a, (-b + root64(disc)) / a] {
                if u > 1e-7 && u < t && (p[2] + u * v[2]).abs() <= h {
                    t = u;
                    n = [(p[0] + u * v[0]) / r, (p[1] + u * v[1]) / r, 0.];
                }
            }
        }
        if v[2].abs() > 1e-14 {
            for sign in [-1., 1.] {
                let u = (h * sign - p[2]) / v[2];
                if u > 1e-7
                    && u < t
                    && dot(
                        [p[0] + u * v[0], p[1] + u * v[1], 0.],
                        [p[0] + u * v[0], p[1] + u * v[1], 0.],
                    ) <= r * r
                {
                    t = u;
                    n = [0., 0., sign]
                }
            }
        }
        return t.is_finite().then(|| (t, rotate(s.r, n)));
    }
    let mut near = f64::NEG_INFINITY;
    let mut far = f64::INFINITY;
    let mut front = [0.; 3];
    let mut back = front;
    #[cfg(not(target_arch = "nvptx64"))]
    let planes = hull.planes.iter().copied();
    #[cfg(target_arch = "nvptx64")]
    let planes = hull.planes.iter().map(|p| ([p[0], p[1], p[2]], p[3]));
    for (n, h) in planes {
        let denom = dot(v, n);
        let gap = h - dot(p, n);
        if denom.abs() < 1e-14 {
            if gap < 0. {
                return None;
            }
            continue;
        }
        let t = gap / denom;
        if denom < 0. && t > near {
            near = t;
            front = n
        }
        if denom > 0. && t < far {
            far = t;
            back = n
        }
        if far < near || far <= 1e-7 {
            return None;
        }
    }
    Some(if near > 1e-7 {
        (near, rotate(s.r, front))
    } else {
        (far, rotate(s.r, back))
    })
}

// GPU payload for a hull is a sequence of seven vec3s per smoothed triangle.
// CPU and NVPTX resolve the same barycentric field at the exact plane hit.
// Only lighting consumes this value. Physics and sensor normals stay planar.
pub(super) fn lighting_normal(s: &Shape, position: V, geometric: V, data: &[f64]) -> V {
    if data.is_empty() {
        return geometric;
    }
    let p = s.r.map(|v| dot(v, sub(position, s.p)));
    let n = s.r.map(|v| dot(v, geometric));
    for t in data.chunks_exact(21) {
        let vector = |k: usize| [t[k], t[k + 1], t[k + 2]];
        if dot(vector(0), n) < 1. - 1e-11 {
            continue;
        }
        let rel = sub(p, vector(3));
        let u = dot(rel, vector(6));
        let v = dot(rel, vector(9));
        if u >= -1e-7 && v >= -1e-7 && u + v <= 1. + 1e-7 {
            let normal = add(
                mul(vector(12), 1. - u - v),
                add(mul(vector(15), u), mul(vector(18), v)),
            );
            return rotate(
                s.r,
                mul(normal, 1. / root64(dot(normal, normal).max(1e-24))),
            );
        }
    }
    geometric
}
