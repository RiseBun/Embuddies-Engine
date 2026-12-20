// Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Modified from engine_collision_primitive.c, engine_core_constraint.c
// and engine_solver.c. Explicit compiled pairs, pyramidal dual PGS.
use super::*;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pair {
    a: usize,
    b: usize,
    pa: V,
    pb: V,
    normal: Option<V>,
    ra: f64,
    rb: f64,
    friction: Option<f64>,
    impratio: f64,
    solref: [f64; 2],
    solimp: [f64; 5],
}
impl Pair {
    pub(super) fn validate(&self, n: usize) -> R<()> {
        let [a, b, width, mid, p] = self.solimp;
        if self.a >= n
            || self.b >= n
            || self.a == self.b
            || self.normal.is_some_and(|x| (dot(&x, &x) - 1.).abs() > 1e-8)
            || self.normal.is_some() && self.ra != 0.
            || self.normal.is_none() && self.ra <= 0.
            || self.rb <= 0.
            || self.friction.is_some_and(|x| x <= 0.)
            || self.impratio <= 0.
            || self.solref[0] * self.solref[1] < 0.
            || !(0.0001..=0.9999).contains(&a)
            || !(0.0001..=0.9999).contains(&b)
            || width < 0.
            || mid <= 0.
            || mid >= 1.
            || p < 1.
        {
            return Err("unsupported contact parameters");
        }
        Ok(())
    }
    fn impedance(&self, gap: f64) -> f64 {
        let [a, b, width, mid, p] = self.solimp;
        if width <= 1e-15 || a == b {
            return (a + b) * 0.5;
        }
        let x = (gap.abs() / width).min(1.);
        let y = if x <= mid {
            x.powf(p) / mid.powf(p - 1.)
        } else {
            1. - (1. - x).powf(p) / (1. - mid).powf(p - 1.)
        };
        a + y * (b - a)
    }
}
impl Model {
    pub(super) fn contacts(
        &self,
        f: &Frames,
        mass: &[Vec<f64>],
        rhs: &[f64],
        v: &[f64],
    ) -> R<(usize, Vec<f64>)> {
        let mut rows = vec![];
        let mut reg = vec![];
        let mut target = vec![];
        let mut count = 0;
        for p in &self.m.pairs {
            let a = add(f.p[p.a], rot(f.q[p.a], p.pa));
            let b = add(f.p[p.b], rot(f.q[p.b], p.pb));
            let mut normal = sub(b, a);
            let dist = if let Some(u) = p.normal {
                normal = rot(f.q[p.a], u);
                dot(&sub(b, a), &normal)
            } else {
                normalize(&mut normal)
            };
            let gap = dist - p.ra - p.rb;
            if gap >= 0. {
                continue;
            }
            let point = sub(b, scale(normal, p.rb + gap * 0.5));
            let ja = self.jac(f, p.a, point);
            let jb = self.jac(f, p.b, point);
            let mut directions = vec![normal];
            let mut diag = self.m.bodies[p.a].invweight + self.m.bodies[p.b].invweight;
            if let Some(mu) = p.friction {
                let y = if normal[1].abs() < 0.5 {
                    unit(1)
                } else {
                    unit(2)
                };
                let mut t = sub(y, scale(normal, dot(&normal, &y)));
                normalize(&mut t);
                directions.clear();
                for axis in [t, cross(normal, t)] {
                    for sign in [1., -1.] {
                        directions.push(add(normal, scale(axis, mu * sign)))
                    }
                }
                diag *= 1. + mu * mu;
            }
            let imp = p.impedance(gap);
            let dmax = p.solimp[1];
            let [tc, z] = p.solref;
            let tc = if tc > 0. { tc.max(2. * self.m.dt) } else { tc };
            let k = if tc > 0. {
                1. / (dmax * dmax * tc * tc * z * z).max(1e-15)
            } else {
                -tc / (dmax * dmax)
            };
            let damp = if z > 0. {
                2. / (dmax * tc).max(1e-15)
            } else {
                -z / dmax
            };
            let mut r = ((1. - imp) * diag / imp).max(1e-15);
            if let Some(mu) = p.friction {
                r *= 2. * mu * mu / p.impratio
            }
            count += 1;
            for dir in directions {
                let j: Vec<_> = jb
                    .iter()
                    .zip(&ja)
                    .map(|(&x, &y)| dot(&sub(x, y), &dir))
                    .collect();
                target.push(-damp * dot(&j, v) - k * imp * gap);
                reg.push(r);
                rows.push(j);
            }
        }
        let mut result = vec![0.; v.len()];
        let n = rows.len();
        if n == 0 {
            return Ok((0, result));
        }
        if n > 1024 {
            return Err("dense contact capacity");
        }
        let factor = ld::Factor::new(&self.parent, mass)?;
        let smooth = factor.solve(rhs.to_vec())?;
        let mut ar = vec![vec![0.; n]; n];
        for i in 0..n {
            let x = factor.solve(rows[i].clone())?;
            for j in 0..n {
                ar[i][j] = dot(&rows[j], &x)
            }
            ar[i][i] += reg[i];
            target[i] -= dot(&rows[i], &smooth)
        }
        let mut lambda = vec![0.; n];
        for _ in 0..2000 {
            let mut change = 0f64;
            let mut peak = 0f64;
            for i in 0..n {
                let val = (lambda[i] + (target[i] - dot(&ar[i], &lambda)) / ar[i][i]).max(0.);
                change = change.max((lambda[i] - val).abs());
                lambda[i] = val;
                peak = peak.max(val)
            }
            if change <= 1e-13 * (1. + peak) {
                for (j, l) in rows.iter().zip(lambda) {
                    for (x, a) in result.iter_mut().zip(j) {
                        *x += a * l
                    }
                }
                return Ok((count, result));
            }
        }
        Err("contact PGS did not converge")
    }
}
