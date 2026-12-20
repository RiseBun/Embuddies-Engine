// Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Modified from engine_solver.c and engine_core_constraint.c, MuJoCo 3.3.1.
// Sparse Newton solve and Polak-Ribiere CG. Monotone line derivative bracketing.
use super::*;
#[derive(Deserialize, Default, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Solver {
    #[default]
    Pgs,
    Newton,
    Cg,
}
pub(super) struct System<'a> {
    pub j: &'a [Vec<f64>],
    pub r: &'a [f64],
    pub target: &'a [f64],
    pub ne: usize,
    // Initial row of each isotropic elliptic contact maps to (friction, scaled mu).
    pub cones: &'a [(f64, f64)],
}
impl System<'_> {
    fn forces(&self, z: &[f64], mut h: Option<&mut [Vec<f64>]>) -> Vec<f64> {
        let mut l = vec![0.; z.len()];
        let mut i = 0;
        while i < l.len() {
            let (fr, mu) = self.cones[i];
            let mut block = [[0.; 3]; 3];
            let size = if fr == 0. { 1 } else { 3 };
            if size == 1 {
                if i < self.ne || z[i] < 0. {
                    l[i] = -z[i] / self.r[i];
                    block[0][0] = 1. / self.r[i]
                }
            } else {
                let n = mu * z[i];
                let t = fr * z[i + 1].hypot(z[i + 2]);
                if n < mu * t {
                    if mu * n + t <= 0. {
                        for a in 0..3 {
                            l[i + a] = -z[i + a] / self.r[i + a];
                            block[a][a] = 1. / self.r[i + a]
                        }
                    } else {
                        let d = 1. / (self.r[i] * (1. + mu * mu));
                        let dir = [1., -fr * fr * z[i + 1] / t, -fr * fr * z[i + 2] / t];
                        let f = d * (t - z[i]);
                        for a in 0..3 {
                            l[i + a] = f * dir[a];
                            for b in 0..3 {
                                block[a][b] = d * dir[a] * dir[b];
                                if a * b != 0 {
                                    block[a][b] += f / t
                                        * ((if a == b { fr * fr } else { 0. }) - dir[a] * dir[b])
                                }
                            }
                        }
                    }
                }
            }
            if let Some(mat) = h.as_deref_mut() {
                for a in 0..size {
                    for b in 0..size {
                        let w = block[a][b];
                        if w == 0. {
                            continue;
                        }
                        for (row, &x) in mat.iter_mut().zip(&self.j[i + a]) {
                            if x != 0. {
                                for (m, y) in row.iter_mut().zip(&self.j[i + b]) {
                                    *m += w * x * y
                                }
                            }
                        }
                    }
                }
            }
            i += size;
        }
        l
    }
    pub(super) fn primal(
        &self,
        mass: &[Vec<f64>],
        factor: &ld::Factor,
        smooth: &[f64],
        newton: bool,
    ) -> R<Vec<f64>> {
        let n = smooth.len();
        let mut x = smooth.to_vec();
        let mut prev = vec![0.; n];
        let mut dir = vec![0.; n];
        let mut old = 0f64;
        for _ in 0..500 {
            let z: Vec<_> = self
                .j
                .iter()
                .zip(self.target)
                .map(|(j, b)| dot(j, &x) - b)
                .collect();
            let mut h = newton.then(|| mass.to_vec());
            let l = self.forces(&z, h.as_deref_mut());
            // Include accumulation roundoff when opposed constraint
            // forces nearly cancel (e.g. simultaneous bilateral limits).
            let mut absolute = vec![0.; n];
            let mut constraint = vec![0.; n];
            for (j, f) in self.j.iter().zip(l) {
                for ((v, sum), a) in constraint.iter_mut().zip(&mut absolute).zip(j) {
                    *sum += (a * f).abs();
                    *v += a * f
                }
            }
            let dx: Vec<_> = x.iter().zip(smooth).map(|(a, b)| a - b).collect();
            let base: Vec<_> = mass.iter().map(|row| dot(row, &dx)).collect();
            let g: Vec<_> = base.iter().zip(&constraint).map(|(a, b)| a - b).collect();
            let residual = dot(&g, &g).sqrt();
            let tol = 1e-12 * (1. + dot(&constraint, &constraint).sqrt());
            // Near-singular contacts can have huge multipliers. Do not
            // accept roundoff cancellation if acceleration is unresolved.
            if residual <= tol
                || (residual <= tol + 8. * f64::EPSILON * dot(&absolute, &absolute).sqrt()
                    && factor.solve(g.clone())?.iter().all(|a| a.abs() < 1e-10))
            {
                return Ok(constraint);
            }
            let pre = if let Some(h) = h {
                cholesky::solve(&h, &g)?
            } else {
                factor.solve(g.clone())?
            };
            let gd = dot(&g, &pre);
            // Preserve conjugacy near convergence with small, positive gradient norms.
            let beta = if newton || old == 0. {
                0.
            } else {
                ((gd - dot(&g, &prev)) / old.max(f64::MIN_POSITIVE)).max(0.)
            };
            for i in 0..n {
                dir[i] = beta * dir[i] - pre[i]
            }
            if dot(&dir, &g) >= 0. {
                for i in 0..n {
                    dir[i] = -pre[i]
                }
            }
            prev = pre;
            old = gd;
            let jv: Vec<_> = self.j.iter().map(|row| dot(row, &dir)).collect();
            let slope = dot(&base, &dir);
            let curvature: f64 = mass
                .iter()
                .zip(&dir)
                .map(|(row, v)| dot(row, &dir) * v)
                .sum();
            let deriv = |t: f64| {
                let at: Vec<_> = z.iter().zip(&jv).map(|(a, b)| a + t * b).collect();
                slope + t * curvature - dot(&self.forces(&at, None), &jv)
            };
            let (mut lo, mut hi) = (0., 1.);
            while deriv(hi) < 0. {
                hi *= 2.;
                if hi > 1e15 {
                    return Err("unbounded constraint search");
                }
            }
            for _ in 0..52 {
                let t = (lo + hi) * 0.5;
                if deriv(t) < 0. {
                    lo = t
                } else {
                    hi = t
                }
            }
            for i in 0..n {
                x[i] += hi * dir[i]
            }
        }
        Err("primal constraint solve did not converge")
    }
}
