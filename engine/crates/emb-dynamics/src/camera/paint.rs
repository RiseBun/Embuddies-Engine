//! Linear-light GGX direct illumination, analytic studio cards and short-range occlusion.
use super::{add, dot, mul, sub, Index, V};
use std::f64::consts::PI;
fn unit(v: V) -> V {
    mul(v, 1. / dot(v, v).max(1e-24).sqrt())
}
fn smith(c: f64, a2: f64) -> f64 {
    2. * c / (c + (a2 + (1. - a2) * c * c).sqrt())
}
fn fresnel(f: V, c: f64) -> V {
    f.map(|x| x + (1. - x) * (1. - c.clamp(0., 1.)).powi(5))
}
fn encode(x: f64) -> u8 {
    let v = x.max(0.);
    let v = ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0., 1.);
    (255.
        * if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1. / 2.4) - 0.055
        })
    .round() as u8
}
pub(super) struct Paint {
    base: V,
    metal: f64,
    rough: f64,
    f0: V,
}
impl Paint {
    pub fn new(rgb: V, [metal, rough]: [f64; 2]) -> Self {
        let base = rgb.map(|x| {
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        });
        Self {
            base,
            metal,
            rough: rough.max(0.06),
            f0: base.map(|x| 0.04 * (1. - metal) + x * metal),
        }
    }
    pub fn shade(&self, tree: &Index, p: V, n: V, d: V, samples: usize) -> [u8; 3] {
        let v = unit(mul(d, -1.));
        let nv = dot(n, v).clamp(0.001, 1.);
        let refl = sub(mul(n, 2. * nv), v);
        let a2 = self.rough.powi(4);
        let ambient = 0.16 + 0.08 * n[2];
        let mut env = 0.07 + 0.14 * (refl[2] + 1.) * 0.5;
        let mut radiance = [0.; 3];
        for (axis, tint, width) in [
            ([-0.55, -0.42, 0.84], [2.8, 2.68, 2.48], 0.26),
            ([0.85, 0.54, 0.48], [1.32, 1.66, 2.05], 0.19),
            ([0.05, 0.15, 1.], [0.68, 0.75, 0.86], 0.43),
        ] {
            let l = unit(axis);
            let spread = width * width + self.rough * self.rough;
            env += 2.1 * width * width / spread * ((dot(l, refl) - 1.) * 2. / spread).exp();
            let nl = dot(n, l).max(0.);
            if nl <= 0. {
                continue;
            }
            let mut visible = 0.;
            for j in 0..samples {
                let ray = if samples == 1 {
                    l
                } else {
                    let theta = (j as f64) * 2.399963229728653;
                    let r = width * ((j as f64 + 0.5) / samples as f64).sqrt();
                    let (s, c) = theta.sin_cos();
                    unit(add(l, [r * c, r * s, -r * (c * l[0] + s * l[1])]))
                };
                if dot(n, ray) > 0. && tree.hit(p, ray, f64::INFINITY, true).is_none() {
                    visible += 1.;
                }
            }
            if visible == 0. {
                continue;
            }
            let h = unit(add(l, v));
            let nh = dot(n, h).clamp(0., 1.);
            let f = fresnel(self.f0, dot(v, h));
            let alpha = a2 + width * width * 0.22;
            let dist = alpha / (PI * (nh * nh * (alpha - 1.) + 1.).powi(2));
            let spec = dist * smith(nv, a2) * smith(nl, a2) / (4. * nv * nl);
            for k in 0..3 {
                radiance[k] += tint[k] * nl * visible / samples as f64
                    * (spec * f[k] + (1. - f[k]) * (1. - self.metal) * self.base[k] / PI)
            }
        }
        let mut ao = 1.;
        for delta in [
            [0.68, 0., 0.],
            [-0.68, 0., 0.],
            [0., 0.68, 0.],
            [0., -0.68, 0.],
            [0., 0., 0.68],
            [0., 0., -0.68],
        ] {
            if tree.hit(p, unit(add(n, delta)), 0.09, true).is_some() {
                ao -= 0.12;
            }
        }
        let f = fresnel(self.f0, nv);
        std::array::from_fn(|k| {
            encode(radiance[k] + ao * (self.base[k] * (1. - self.metal) * ambient + f[k] * env))
        })
    }
}
