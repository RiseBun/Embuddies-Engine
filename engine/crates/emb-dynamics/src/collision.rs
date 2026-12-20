//! Narrow phase for spheres and oriented boxes. Normals point from A to B.
use super::*;
#[derive(Clone)]
#[cfg_attr(target_arch = "nvptx64", derive(Copy, Default))]
pub(super) struct Shape {
    pub p: V,
    pub r: R,
    pub half: V,
    pub sphere: bool,
    #[cfg(not(target_arch = "nvptx64"))]
    pub hull: Option<std::sync::Arc<crate::convex::Hull>>,
    #[cfg(target_arch = "nvptx64")]
    pub hull: Option<crate::convex::Hull>,
}
fn bounded(x: f64, h: f64) -> f64 {
    if x < -h {
        -h
    } else if x > h {
        h
    } else {
        x
    }
}
impl Shape {
    pub(super) fn bounds(&self) -> (V, V) {
        if self.complex() {
            if let Some(h) = &self.hull {
                return h.bounds(self);
            }
        }
        (self.p, ID.map(|d| self.radius(d)))
    }
    pub(super) fn complex(&self) -> bool {
        #[cfg(target_arch = "nvptx64")]
        {
            self.hull.is_some_and(|h| !h.simple)
        }
        #[cfg(not(target_arch = "nvptx64"))]
        {
            self.hull.is_some()
        }
    }
    fn radius(&self, d: V) -> f64 {
        if self.sphere {
            return self.half[0];
        }
        dot(self.half, self.r.map(|e| dot(e, d).abs()))
    }
    fn support(&self, d: V) -> V {
        let mut p = self.p;
        for i in 0..3 {
            let x = dot(d, self.r[i]);
            if x.abs() > 1e-9 {
                p = add(p, mul(self.r[i], self.half[i] * x.signum()))
            }
        }
        p
    }
    fn closest(&self, p: V) -> V {
        let mut point = self.p;
        for i in 0..3 {
            point = add(
                point,
                mul(
                    self.r[i],
                    bounded(dot(sub(p, self.p), self.r[i]), self.half[i]),
                ),
            )
        }
        point
    }
}
pub(super) type Hit = (V, V, f64);
fn ball(a: &Shape, b: &Shape) -> Vec<Hit> {
    let c = if b.sphere { b.p } else { b.closest(a.p) };
    let d = sub(c, a.p);
    let l = root64(dot(d, d));
    let mut depth = a.half[0] - l + if b.sphere { b.half[0] } else { 0. };
    if depth < 0. {
        return vec![];
    }
    let n = if l > 1e-12 {
        mul(d, 1. / l)
    } else if b.sphere {
        ID[0]
    } else {
        let v = sub(a.p, b.p);
        let mut best = f64::INFINITY;
        let mut axis = ID[0];
        for i in 0..3 {
            let x = dot(v, b.r[i]);
            let gap = b.half[i] - x.abs();
            if gap < best {
                best = gap;
                axis = mul(b.r[i], -x.signum())
            }
        }
        depth += best;
        axis
    };
    vec![(add(a.p, mul(n, a.half[0] - depth * 0.5)), n, depth)]
}
fn clip(poly: Vec<V>, o: V, n: V, h: f64) -> Vec<V> {
    let mut out = vec![];
    let Some(mut a) = poly.last().copied() else {
        return out;
    };
    let mut da = dot(sub(a, o), n) - h;
    for b in poly {
        let db = dot(sub(b, o), n) - h;
        if (da > 0.) != (db > 0.) {
            out.push(add(a, mul(sub(b, a), da / (da - db))))
        }
        if db <= 0. {
            out.push(b)
        }
        a = b;
        da = db;
    }
    out
}
fn face(a: &Shape, b: &Shape, k: usize, n: V) -> Vec<Hit> {
    let mut j = 0;
    for i in 1..3 {
        if dot(n, b.r[i]).abs() > dot(n, b.r[j]).abs() {
            j = i
        }
    }
    let center = sub(b.p, mul(b.r[j], dot(n, b.r[j]).signum() * b.half[j]));
    let side = |i: usize| mul(b.r[i % 3], b.half[i % 3]);
    let u = side(j + 1);
    let v = side(j + 2);
    let mut poly = vec![
        add(add(center, u), v),
        add(sub(center, u), v),
        sub(sub(center, u), v),
        sub(add(center, u), v),
    ];
    for i in 0..3 {
        if i != k {
            for s in [-1., 1.] {
                poly = clip(poly, a.p, mul(a.r[i], s), a.half[i])
            }
        }
    }
    poly.into_iter()
        .filter_map(|p| {
            let depth = a.half[k] - dot(sub(p, a.p), n);
            (depth >= 0.).then_some((add(p, mul(n, depth * 0.5)), n, depth))
        })
        .collect()
}
pub(super) fn hits(a: &Shape, b: &Shape) -> Vec<Hit> {
    let d = sub(b.p, a.p);
    if (0..3).any(|i| d[i].abs() > a.radius(ID[i]) + b.radius(ID[i])) {
        return vec![];
    }
    if a.complex() || b.complex() {
        return crate::convex::collide(a, b);
    }
    if a.sphere {
        return ball(a, b);
    }
    if b.sphere {
        return ball(b, a)
            .into_iter()
            .map(|(p, n, x)| (p, mul(n, -1.), x))
            .collect();
    }
    let mut best = f64::INFINITY;
    let mut normal = ID[0];
    let mut k = 0;
    for i in 0..15 {
        let mut axis = match i {
            0..=2 => a.r[i],
            3..=5 => b.r[i - 3],
            _ => cross(a.r[(i - 6) / 3], b.r[i % 3]),
        };
        let len = root64(dot(axis, axis));
        if len < 1e-9 {
            continue;
        }
        axis = mul(axis, 1. / len);
        let dist = dot(d, axis);
        let overlap = a.radius(axis) + b.radius(axis) - dist.abs();
        if overlap < 0. {
            return vec![];
        }
        if overlap + 1e-9 < best {
            best = overlap;
            normal = mul(axis, dist.signum());
            k = i
        }
    }
    if k < 3 {
        return face(a, b, k, normal);
    }
    if k < 6 {
        return face(b, a, k - 3, mul(normal, -1.))
            .into_iter()
            .map(|(p, _, x)| (p, normal, x))
            .collect();
    }
    // Closest points of the two supporting edges.
    let i = (k - 6) / 3;
    let j = k % 3;
    let u = a.r[i];
    let v = b.r[j];
    let p = a.support(normal);
    let q = b.support(mul(normal, -1.));
    let w = sub(q, p);
    let c = dot(u, v);
    let t = bounded(
        (dot(w, u) - c * dot(w, v)) / (1. - c * c).max(1e-15),
        a.half[i],
    );
    let s = bounded(t * c - dot(w, v), b.half[j]);
    vec![(
        mul(add(add(p, mul(u, t)), add(q, mul(v, s))), 0.5),
        normal,
        best,
    )]
}

// Linear cast against the rounded box (or a point for sphere/sphere).
// Between slab crossings the squared distance to the box is quadratic.
// Solving each interval avoids phantom contacts near corners of an inflated AABB.
fn cast_ball(a: &Shape, b: &Shape, u: V) -> Option<f64> {
    let r = a.half[0] + if b.sphere { b.half[0] } else { 0. };
    let half = if b.sphere { [0.; 3] } else { b.half };
    let p = b.r.map(|axis| dot(sub(a.p, b.p), axis));
    let v = b.r.map(|axis| dot(u, axis));
    let mut lo = 0.;
    for _ in 0..7 {
        let mut hi = 1.;
        for i in 0..3 {
            if v[i] != 0. {
                for side in [-half[i], half[i]] {
                    let t = (side - p[i]) / v[i];
                    if t > lo && t < hi {
                        hi = t;
                    }
                }
            }
        }
        let mut x = [0.; 3];
        let mut w = [0.; 3];
        for i in 0..3 {
            let mid = p[i] + 0.5 * (lo + hi) * v[i];
            if mid.abs() > half[i] {
                x[i] = p[i] + lo * v[i] - mid.signum() * half[i];
                w[i] = v[i];
            }
        }
        let c = dot(x, x) - r * r;
        if c <= 0. {
            return (lo > 0.).then_some(lo);
        }
        let b = -dot(x, w);
        let disc = b * b - dot(w, w) * c;
        if b > 0. && disc > 0. {
            let t = lo + c / (b + root64(disc));
            if t <= hi {
                return Some(t);
            }
        }
        if hi >= 1. {
            break;
        }
        lo = hi;
    }
    None
}
// Fractions of a tick. The two OBB intervals must overlap simultaneously
// on all six face normals and the nine edge cross products.
pub(super) fn cast(a: &Shape, b: &Shape, u: V) -> Option<f64> {
    if a.sphere {
        return cast_ball(a, b, u);
    }
    if b.sphere {
        return cast_ball(b, a, mul(u, -1.));
    }
    let mut lo = 0f64;
    let mut hi = 1f64;
    let d = sub(b.p, a.p);
    for i in 0..15 {
        let axis = match i {
            0..=2 => a.r[i],
            3..=5 => b.r[i - 3],
            _ => cross(a.r[(i - 6) / 3], b.r[i % 3]),
        };
        if dot(axis, axis) < 1e-18 {
            continue;
        }
        let r = a.radius(axis) + b.radius(axis);
        let x = dot(d, axis);
        let v = dot(u, axis);
        if v == 0. {
            if x.abs() > r {
                return None;
            }
        } else {
            let t = (x - r) / v;
            let s = (x + r) / v;
            lo = lo.max(t.min(s));
            hi = hi.min(t.max(s));
            if lo >= hi {
                return None;
            }
        }
    }
    (lo > 0.).then_some(lo)
}
