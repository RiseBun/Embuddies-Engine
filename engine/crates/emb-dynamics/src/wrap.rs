// Modified Rust port of MuJoCo 3.3.1 engine_util_misc.c, mju_wrap and helpers.
// Copyright 2021 DeepMind Technologies Limited. Apache-2.0, see THIRD_PARTY.md.
// All planar vectors use zero z. No allocation or host math in the device path.
mod wrapping {
    use super::*;
    use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    const EPS: f64 = 1e-15;
    pub(super) const STRIDE: usize = 25;
    pub(super) fn stride(kind: f64) -> usize {
        if kind == 2. {
            STRIDE
        } else {
            9
        }
    }
    fn len(p: V) -> f64 {
        root64(dot(p, p))
    }
    fn unit(p: V) -> V {
        let n = len(p);
        if n < EPS {
            ID[0]
        } else {
            mul(p, 1. / n)
        }
    }
    // atan2(y,x) for y >= 0, reduced to an odd polynomial on |t| <= sqrt(2)-1.
    fn angle(y: f64, x: f64) -> f64 {
        let a = x.abs();
        if a == 0. {
            return FRAC_PI_2;
        }
        let t = if y > a { a / y } else { y / a };
        let (r, base) = if t > core::f64::consts::SQRT_2 - 1. {
            ((t - 1.) / (t + 1.), FRAC_PI_4)
        } else {
            (t, 0.)
        };
        let mut h = 0.;
        for j in (0..23).rev() {
            h = 1. / (2 * j + 1) as f64 - r * r * h;
        }
        let z = base + r * h;
        let z = if y > a { FRAC_PI_2 - z } else { z };
        if x < 0. {
            PI - z
        } else {
            z
        }
    }
    fn acos(t: f64) -> f64 {
        angle(root64((1. - t * t).max(0.)), t)
    }
    fn asin(t: f64) -> f64 {
        angle(t.abs(), root64((1. - t * t).max(0.))).copysign(t)
    }
    fn det(a: V, b: V) -> f64 {
        a[0] * b[1] - a[1] * b[0]
    }
    fn intersects(a: V, p: V, b: V, q: V) -> bool {
        let u = sub(p, a);
        let v = sub(q, b);
        let d = det(u, v);
        if d.abs() < EPS {
            return false;
        }
        let w = sub(b, a);
        (0.0..=1.).contains(&(det(w, v) / d)) && (0.0..=1.).contains(&(det(w, u) / d))
    }
    fn circle(a: V, b: V, r: f64, side: Option<V>) -> Option<(V, V, f64)> {
        let aa = dot(a, a);
        let bb = dot(b, b);
        let rr = r * r;
        let d = sub(b, a);
        let dd = dot(d, d);
        if aa < rr || bb < rr || dd < EPS {
            return None;
        }
        let closest = add(a, mul(d, bound(-dot(a, d) / dd, 0., 1.)));
        if dot(closest, closest) > rr && side.map_or(true, |s| dot(s, closest) >= 0.) {
            return None;
        }
        let tangent = |p: V, n: f64, s: f64| {
            let h = s * r * root64(n - rr);
            [(rr * p[0] + h * p[1]) / n, (rr * p[1] - h * p[0]) / n, 0.]
        };
        let mut best = None;
        let mut score = f64::NEG_INFINITY;
        for sign in [1., -1.] {
            let p = tangent(a, aa, sign);
            let q = tangent(b, bb, -sign);
            if intersects(a, p, b, q) {
                continue;
            }
            let chord = sub(p, q);
            let value = side.map_or(-dot(chord, chord), |s| dot(unit(add(p, q)), s));
            if value >= score {
                score = value;
                let mut arc = acos(dot(unit(p), unit(q)));
                if sign * det(p, q) > 0. {
                    arc = 2. * PI - arc;
                }
                best = Some((p, q, -sign * arc));
            }
        }
        best
    }
    fn inside(a: V, b: V, r: f64) -> Option<(V, V, f64)> {
        let la = len(a);
        let lb = len(b);
        let d = sub(b, a);
        let dd = dot(d, d);
        if la <= r || lb <= r {
            return None;
        }
        if dd > EPS {
            let t = -dot(a, d) / dd;
            if t > 0. && t < 1. && len(add(a, mul(d, t))) <= r {
                return None;
            }
        }
        let mid = mul(unit(mul(add(a, b), 0.5)), r);
        let fallback = Some((mid, mid, 0.));
        let c = (la * la + lb * lb - dd) / (2. * la * lb);
        if c < -1. + EPS {
            return None;
        }
        if c > 1. - EPS {
            return fallback;
        }
        let x = r / la;
        let y = r / lb;
        let g = acos(c);
        let mut z = 1. - 1e-7;
        let slope = |k: f64, t: f64| k / root64((1. - t * t * k * k).max(0.)).max(EPS);
        for i in 0..20 {
            let f = asin(x * z) + asin(y * z) - 2. * asin(z) + g;
            if f > 1e-6 || (i == 0 && f > 0.) {
                return fallback;
            }
            if f.abs() <= 1e-6 {
                let (p, k) = if det(a, b) > 0. { (a, x) } else { (b, y) };
                let v = mul(spin(ID[2], asin(z) - asin(k * z), unit(p)), r);
                return Some((v, v, 0.));
            }
            let df = slope(x, z) + slope(y, z) - 2. * slope(1., z);
            if df > -EPS {
                return fallback;
            }
            z -= f / df;
        }
        fallback
    }
    pub(super) struct Arc {
        pub start: V,
        pub end: V,
        pub length: f64,
        #[cfg(not(target_arch = "nvptx64"))]
        pub origin: V,
        #[cfg(not(target_arch = "nvptx64"))]
        pub axis: V,
        #[cfg(not(target_arch = "nvptx64"))]
        pub sweep: f64,
        #[cfg(not(target_arch = "nvptx64"))]
        pub rise: f64,
    }
    // Record after the two mounts and divisor: kind, radius, obstacle mount,
    // local X/Y basis, optional side mount (-2 indicates absent).
    pub(super) fn route(s: &[f64], f: &[Frame], a: V, b: V) -> Option<Arc> {
        if s.len() < STRIDE || s[9] == 0. {
            return None;
        }
        let r = s[10];
        let o = CableEval::point(&s[11..], f);
        let world = |i: usize| {
            let v = [s[i], s[i + 1], s[i + 2]];
            if s[11] < 0. {
                v
            } else {
                rotate(f[s[11] as usize].r, v)
            }
        };
        let mut x = world(15);
        let mut y = world(18);
        let mut axis = cross(x, y);
        let u = sub(a, o);
        let v = sub(b, o);
        if len(u) < EPS || len(v) < EPS {
            return None;
        }
        let cylinder = s[9] == 2.;
        if !cylinder {
            let first = unit(u);
            let mut normal = cross(u, v);
            if len(normal) < EPS {
                let basis = [x, y, axis];
                let [i, j, k] = basis.map(|w| dot(first, w).abs());
                let major = if j > i && j > k {
                    1
                } else if k > i && k > j {
                    2
                } else {
                    0
                };
                normal = cross(first, add(basis[(major + 1) % 3], basis[(major + 2) % 3]));
            }
            x = first;
            axis = unit(normal);
            y = unit(cross(axis, x));
        }
        let project = |p: V| [dot(p, x), dot(p, y), 0.];
        let l = project(u);
        let h = project(v);
        let side = (s[21] != -2.).then(|| sub(CableEval::point(&s[21..], f), o));
        let (p, q, sweep) = if side.is_some_and(|z| len(z) < r) {
            inside(l, h, r)
        } else {
            circle(l, h, r, side.map(|z| mul(unit(project(z)), r)))
        }?;
        let arc = r * sweep.abs();
        let (z0, z1) = if cylinder {
            let left = len(sub(l, p));
            let total = left + arc + len(sub(h, q));
            if total < EPS {
                return None;
            }
            let z = dot(axis, u);
            let dz = dot(axis, v) - z;
            (z + dz * left / total, z + dz * (left + arc) / total)
        } else {
            (0., 0.)
        };
        let lift = |p: V, z: f64| add(o, add(add(mul(x, p[0]), mul(y, p[1])), mul(axis, z)));
        let rise = z1 - z0;
        Some(Arc {
            start: lift(p, z0),
            end: lift(q, z1),
            length: root64(arc * arc + rise * rise),
            #[cfg(not(target_arch = "nvptx64"))]
            origin: add(o, mul(axis, z0)),
            #[cfg(not(target_arch = "nvptx64"))]
            axis,
            #[cfg(not(target_arch = "nvptx64"))]
            sweep,
            #[cfg(not(target_arch = "nvptx64"))]
            rise,
        })
    }
}
