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
