//! Object-frame retargeting and closed-loop demonstration generation.
//! Input/output matrices are row-major; internal forward kinematics uses columns.
use super::{cross, dot, mul, solve, sub, Model, R, V};
pub type Pose = [[f64; 4]; 4];
pub type Sample = (Vec<f64>, Pose, Vec<f64>);
fn valid(a: &Pose) -> bool {
    if !a.iter().flatten().all(|x| x.is_finite()) || a[3] != [0., 0., 0., 1.] {
        return false;
    }
    let [x, y, z] = [0, 1, 2].map(|i| [a[i][0], a[i][1], a[i][2]]);
    [x, y, z].iter().all(|v| (dot(*v, *v) - 1.).abs() < 1e-5)
        && dot(x, y).abs() < 1e-5
        && dot(sub(cross(x, y), z), sub(cross(x, y), z)) < 1e-10
}
fn pos(a: &Pose) -> V {
    [a[0][3], a[1][3], a[2][3]]
}
fn row(a: &Pose, i: usize) -> V {
    [a[i][0], a[i][1], a[i][2]]
}
fn pose(p: V, r: R) -> Pose {
    let mut a = [[0.; 4]; 4];
    for i in 0..3 {
        a[i] = [r[0][i], r[1][i], r[2][i], p[i]]
    }
    a[3][3] = 1.;
    a
}
pub fn retarget(path: &[Pose], from: Pose, to: Pose) -> Result<Vec<Pose>, &'static str> {
    if path.is_empty() || !valid(&from) || !valid(&to) || !path.iter().all(valid) {
        return Err("expected nonempty rigid SE(3) trajectory");
    }
    let rows = [0, 1, 2].map(|i| [0, 1, 2].map(|j| dot(row(&to, i), row(&from, j))));
    path.iter()
        .map(|a| {
            let mut b = *a;
            for i in 0..3 {
                for j in 0..3 {
                    b[i][j] = dot(rows[i], [a[0][j], a[1][j], a[2][j]])
                }
                b[i][3] = to[i][3] + dot(rows[i], sub(pos(a), pos(&from)));
            }
            if !valid(&b) {
                return Err("non-rigid result");
            }
            Ok(b)
        })
        .collect()
}
fn log_rotation(goal: &Pose, now: &Pose) -> V {
    let r = [0, 1, 2].map(|i| [0, 1, 2].map(|j| dot(row(goal, i), row(now, j))));
    let w = mul(
        [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]],
        0.5,
    );
    let s = dot(w, w).sqrt();
    let c = ((r[0][0] + r[1][1] + r[2][2] - 1.) * 0.5).clamp(-1., 1.);
    if c >= 0. && s < 1e-10 {
        return w;
    }
    let angle = s.atan2(c);
    if s > 1e-5 || c > 0. {
        return mul(w, angle / s);
    }
    // Near pi the skew part vanishes. Recover the axis from the symmetric part.
    let i = (0..3).max_by(|&i, &j| r[i][i].total_cmp(&r[j][j])).unwrap();
    let mut axis = [0, 1, 2].map(|j| (r[i][j] + r[j][i]) * 0.5);
    axis[i] -= c;
    mul(
        axis,
        (if dot(axis, w) < 0. { -angle } else { angle }) / dot(axis, axis).sqrt(),
    )
}
impl Model {
    pub fn demonstrate(
        &self,
        link: usize,
        point: V,
        path: &[Pose],
        steps: usize,
    ) -> Result<(Vec<Sample>, f64, f64), &'static str> {
        if path.is_empty()
            || !path.iter().all(valid)
            || !point.iter().all(|x| x.is_finite())
            || !(1..=1000).contains(&steps)
            || path.len() > 1_000_000 / steps
            || link >= self.links.len()
        {
            return Err("invalid demonstration");
        }
        let mut state = self.zero();
        let zero = state.v.clone();
        let mut samples = Vec::with_capacity(path.len());
        for goal in path {
            let (p, r, mut j, tau) = self.evaluate(&state, &zero, link, point)?;
            let now = pose(p, r);
            let [x, y, z] = sub(pos(goal), p);
            let [a, b, c] = log_rotation(goal, &now);
            let mut e = [x, y, z, a, b, c];
            // Project dependent drives into their independent columns before solving.
            for (i, l) in self.links.iter().enumerate() {
                if let Some(k) = l.coupled {
                    for d in 0..6 {
                        j[k][d] += j[i][d]
                    }
                    j[i] = [0.; 6]
                }
                if l.kp == 0. {
                    j[i] = [0.; 6]
                }
            }
            let mut gram = [0.; 36];
            for i in 0..6 {
                gram[6 * i + i] = 0.0025;
                for k in 0..=i {
                    gram[6 * i + k] += j.iter().map(|col| col[i] * col[k]).sum::<f64>()
                }
            }
            solve(&mut gram, &mut e, 6)?;
            let mut u = zero.clone();
            for (i, l) in self.links.iter().enumerate() {
                if let Some(k) = l.coupled {
                    u[i] = u[k];
                    continue;
                }
                let delta = j[i].iter().zip(e).map(|(x, y)| x * y).sum::<f64>();
                let bound = if l.slide { 0.012 } else { 0.12 };
                let bias = if l.kp > 0. { tau[i] / l.kp } else { 0. };
                u[i] = (state.q[i] + delta.clamp(-bound, bound) + bias)
                    .clamp(l.limits[0], l.limits[1]);
            }
            let q = state.q.clone();
            self.advance(&mut state, &u, steps)?;
            samples.push((q, now, u));
        }
        let (p, r, _, _) = self.evaluate(&state, &zero, link, point)?;
        let goal = path.last().unwrap();
        let dp = sub(pos(goal), p);
        let dr = log_rotation(goal, &pose(p, r));
        Ok((samples, dot(dp, dp).sqrt(), dot(dr, dr).sqrt()))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rigid() {
        let id = pose([0.; 3], [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
        let mut b = id;
        b[0][0] = -1.;
        b[1][1] = -1.;
        b[0][3] = 2.;
        assert_eq!(retarget(&[id], id, b).unwrap(), [b]);
        assert!((log_rotation(&b, &id)[2] - std::f64::consts::PI).abs() < 1e-12);
        b[0][0] = 1.;
        assert!(retarget(&[b], id, id).is_err());
    }
}
