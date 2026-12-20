// Native port of the RK4 tableau and tangent-space update in
// MuJoCo 3.3.1 engine_forward.c (see THIRD_PARTY.md).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Integrator {
    #[default]
    Euler = 0,
    ImplicitFast = 1,
    Rk4 = 2,
    Implicit = 3,
}
#[cfg(target_arch = "nvptx64")]
impl Integrator {
    fn decode(value: i64) -> Self {
        match value {
            1 => Self::ImplicitFast,
            2 => Self::Rk4,
            3 => Self::Implicit,
            _ => Self::Euler,
        }
    }
}
const RK_WEIGHT: [f64; 4] = [1. / 6., 1. / 3., 1. / 3., 1. / 6.];
const RK_NEXT: [f64; 4] = [0.5, 0.5, 1., 1.];
impl Equations<'_> {
    fn step(
        &self,
        q: &mut [f64],
        v: &mut [f64],
        ctrl: &[f64],
        effort: Option<&[f64]>,
        f: &mut [Frame],
        m: &mut [f64],
        b: &mut [f64],
        mut solve: impl FnMut(
            usize,
            &mut [f64],
            &mut [f64],
            &mut [Frame],
            &mut [f64],
            &mut [f64],
        ) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if self.integrator != Integrator::Rk4 {
            self.velocity(q, v, ctrl, effort, f, m, b)?;
            return solve(3, q, v, f, m, b);
        }
        // The solve returns a full-dt velocity kick without any drift.
        // Rebuild every intermediate state from the original coordinates.
        let mut x = [[0.; 5]; STOP_CAPACITY];
        for i in 0..q.len() {
            x[i][0] = q[i];
            x[i][1] = v[i];
        }
        for stage in 0..4 {
            for i in 0..q.len() {
                x[i][2] = v[i];
            }
            self.velocity(q, v, ctrl, effort, f, m, b)?;
            solve(stage, q, v, f, m, b)?;
            for i in 0..q.len() {
                let s = &mut x[i];
                let dv = v[i] - s[2];
                s[3] += RK_WEIGHT[stage] * s[2];
                s[4] += RK_WEIGHT[stage] * dv;
                let (speed, kick) = if stage == 3 { (s[3], s[4]) } else { (s[2], dv) };
                let link = &self.links[i];
                let pos = s[0] + self.dt * RK_NEXT[stage] * speed;
                let vel = s[1] + RK_NEXT[stage] * kick;
                if !pos.is_finite() || !vel.is_finite() || (!link.slide && pos.abs() > 64.) {
                    return Err("invalid RK4 state");
                }
                q[i] = if link.limit_response.is_some() {
                    pos
                } else {
                    bound(pos, link.limits[0], link.limits[1])
                };
                v[i] = vel;
            }
            self.sync_followers(q, v);
        }
        Ok(())
    }
}

// Nonsymmetric modified inertia solve for mjINT_IMPLICIT. The tree's
// velocity bias is quadratic. Polarization at v +/- e_j gives its exact
// derivative without a finite-difference step or a gravity subtraction.
fn solve_pivot<const N: usize>(a: &mut [[f64; N]; N], rhs: &mut [f64]) -> Result<(), &'static str> {
    let n = rhs.len();
    for j in 0..n {
        let mut k = j;
        for i in j + 1..n {
            if a[i][j].abs() > a[k][j].abs() {
                k = i;
            }
        }
        if k != j {
            a.swap(k, j);
            rhs.swap(k, j);
        }
        if a[j][j] == 0. || !a[j][j].is_finite() {
            return Err("singular implicit inertia");
        }
        for i in j + 1..n {
            if a[i][j] == 0. {
                continue;
            }
            let r = a[i][j] / a[j][j];
            for c in j + 1..n {
                a[i][c] -= r * a[j][c];
            }
            rhs[i] -= r * rhs[j];
        }
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            rhs[i] -= a[i][j] * rhs[j];
        }
        rhs[i] /= a[i][i];
        if !rhs[i].is_finite() {
            return Err("nonfinite implicit increment");
        }
    }
    Ok(())
}
impl Equations<'_> {
    fn bias_column(&self, q: &[f64], v: &[f64], f: &mut [Frame], out: &mut [f64]) {
        self.frames(q, v, f);
        let mut force = [TreeForce::default(); TREE_CAP];
        for i in (0..q.len()).rev() {
            let l = &self.links[i];
            force[i].merge(TreeForce::body(l, f[i], [0.; 3]));
            out[i] = force[i].project(l, f[i]);
            if let Some(p) = l.parent {
                let mut child = force[i];
                child.shift(sub(f[i].p, f[p].p));
                force[p].merge(child);
            }
        }
    }
    fn implicit_kick(
        &self,
        q: &[f64],
        initial: &[f64],
        v: &mut [f64],
        ctrl: &[f64],
        effort: Option<&[f64]>,
        f: &mut [Frame],
        m: &mut [f64],
        b: &mut [f64],
    ) -> Result<(), &'static str> {
        let n = q.len();
        if n == 0 {
            return Ok(());
        }
        let mut a = [[0.; TREE_CAP]; TREE_CAP];
        let mut rhs = [0.; TREE_CAP];
        let mut d = [0.; TREE_CAP];
        let mut plus = [0.; TREE_CAP];
        let raw = Equations {
            gravity: [0.; 3],
            ..*self
        };
        let master = |i: usize| self.links[i].coupled.unwrap_or(i);
        self.assemble(q, initial, f, m, b);
        for i in 0..n {
            let row = master(i);
            if row != i {
                a[i][i] = 1.;
            }
            for j in 0..n {
                if !self.pattern.has(i, j) {
                    continue;
                }
                let mass = m[self.pattern.index(i, j)];
                a[row][master(j)] += mass;
                rhs[row] += mass * (v[master(j)] - initial[master(j)]);
            }
            let l = &self.links[i];
            let drive = l.drive(ctrl[row], q[i], initial[i]) + effort.map_or(0., |u| u[i]);
            a[row][row] += self.dt * l.implicit_damping(drive, Integrator::ImplicitFast);
        }
        for row in Cables(self.tendons) {
            let x = CableEval::measure(row, q, initial, self.links, f);
            let (_, damping) = x.load(row, ctrl);
            for i in 0..n {
                for j in 0..n {
                    if !self.pattern.has(i, j) {
                        continue;
                    }
                    a[master(i)][master(j)] += self.dt * damping * x.j[i] * x.j[j];
                }
            }
        }
        self.drag_rows(initial, f, |last, j, _, damping| {
            for row in 0..=last {
                if j[row] != 0. {
                    for col in 0..=last {
                        a[master(row)][master(col)] += self.dt * damping * j[row] * j[col];
                    }
                }
            }
        });
        d[..n].copy_from_slice(&initial[..n]);
        for j in 0..n {
            d[j] = initial[j] + 1.;
            raw.bias_column(q, &d[..n], f, &mut plus[..n]);
            d[j] = initial[j] - 1.;
            raw.bias_column(q, &d[..n], f, b);
            d[j] = initial[j];
            for i in 0..n {
                a[master(i)][master(j)] += 0.5 * self.dt * (plus[i] - b[i]);
            }
        }
        solve_pivot(&mut a, &mut rhs[..n])?;
        for i in 0..n {
            v[i] = initial[master(i)] + rhs[master(i)];
        }
        self.frames(q, initial, f);
        Ok(())
    }
}
