// Free-body position derivatives refer to the body origin. Angular
// derivatives live in the local tangent space, as for mj_integratePos.
#[derive(Clone, Copy, Default)]
struct RkBody {
    p: V,
    quat: [f64; 4],
    v: V,
    w: V,
    sum_v: V,
    sum_w: V,
    sum_dv: V,
    sum_dw: V,
    stage_v: V,
    stage_w: V,
}
impl RkBody {
    fn prepare(&mut self, b: &Body, stage: usize) {
        let r = basis(b.quat);
        let v = add(b.v, cross(b.w, sub(b.p, b.center())));
        let w = r.map(|a| dot(a, b.w));
        if stage == 0 {
            *self = Self {
                p: b.p,
                quat: b.quat,
                v,
                w,
                ..Self::default()
            };
        }
        self.stage_v = b.v;
        self.stage_w = b.w;
        self.sum_v = add(self.sum_v, mul(v, RK_WEIGHT[stage]));
        self.sum_w = add(self.sum_w, mul(w, RK_WEIGHT[stage]));
    }
    fn finish(&mut self, b: &mut Body, stage: usize, h: f64) -> Result<(), &'static str> {
        let r = basis(b.quat);
        let offset = sub(b.p, b.center());
        let angular = sub(b.w, self.stage_w);
        let dv = add(
            sub(b.v, self.stage_v),
            add(
                cross(angular, offset),
                mul(cross(self.stage_w, cross(self.stage_w, offset)), h),
            ),
        );
        let dw = r.map(|a| dot(a, angular));
        self.sum_dv = add(self.sum_dv, mul(dv, RK_WEIGHT[stage]));
        self.sum_dw = add(self.sum_dw, mul(dw, RK_WEIGHT[stage]));
        let (speed, spin, dv, dw) = if stage == 3 {
            (self.sum_v, self.sum_w, self.sum_dv, self.sum_dw)
        } else {
            (
                add(self.stage_v, cross(self.stage_w, offset)),
                r.map(|a| dot(a, self.stage_w)),
                dv,
                dw,
            )
        };
        let a = RK_NEXT[stage];
        let mag = root64(dot(spin, spin));
        if !(h * mag < 1e6) {
            return Err("invalid RK4 angular velocity");
        }
        b.quat = self.quat;
        if mag > 0. {
            let (s, c) = trig(0.5 * h * a * mag);
            let [x, y, z] = mul(spin, s / mag);
            b.quat = product(self.quat, [c, x, y, z]);
            normalize(&mut b.quat)?;
        }
        b.p = add(self.p, mul(speed, h * a));
        b.w = rotate(basis(b.quat), add(self.w, mul(dw, a)));
        b.v = add(add(self.v, mul(dv, a)), cross(b.w, sub(b.center(), b.p)));
        if !b.v.iter().chain(&b.w).chain(&b.p).all(|x| x.is_finite()) {
            return Err("invalid RK4 body");
        }
        Ok(())
    }
}

impl Body {
    // A welded body has one generalized velocity but multiple local flow
    // velocities. Shift each force and its derivative back to the common COM.
    fn fluid_wrench(&self, m: &Equations, id: usize, v: V, w: V, delta: Option<(V, V)>) -> (V, V) {
        let r = basis(self.quat);
        let com = self.inertial.map_or([0.; 3], |a| a.0);
        let mut force = [0.; 3];
        let mut torque = [0.; 3];
        let mut apply = |d: DragBox, arm: V| {
            let flow = sub(add(v, cross(w, arm)), m.fluid.wind);
            let (f, t) = if let Some((dv, dw)) = delta {
                (
                    d.resistance(false, flow, add(dv, cross(dw, arm))),
                    d.resistance(true, w, dw),
                )
            } else {
                (d.apply(false, flow), d.apply(true, w))
            };
            force = add(force, f);
            torque = add(torque, add(t, cross(arm, f)));
        };
        let mut found = false;
        for (mass, c, t) in m.sections_for(-1. - id as f64) {
            found = true;
            apply(m.fluid.drag(mass, t, r), rotate(r, sub(c, com)));
        }
        if !found {
            apply(self.drag_box(m.fluid), [0.; 3]);
        }
        (force, torque)
    }
    fn implicit_spin(
        &mut self,
        state: &RkBody,
        h: f64,
        m: &Equations,
        id: usize,
        full: bool,
    ) -> Result<(), &'static str> {
        let w = state.stage_w;
        let fluid = m.fluid;
        if fluid.enabled() && m.sections_for(-1. - id as f64).next().is_some() {
            let v = state.stage_v;
            let mut rhs = [0.; 6];
            rhs[..3].copy_from_slice(&sub(self.v, v));
            rhs[3..].copy_from_slice(&sub(self.w, w));
            let mut system = [[0.; 6]; 6];
            for j in 0..6 {
                let mut dv = [0.; 3];
                let mut dw = [0.; 3];
                if j < 3 {
                    dv[j] = 1.;
                } else {
                    dw[j - 3] = 1.;
                }
                let (f, t) = self.fluid_wrench(m, id, v, w, Some((dv, dw)));
                let mut angular = self.inv(t);
                if full && j >= 3 {
                    self.w = add(w, dw);
                    let plus = self.gyro();
                    self.w = sub(w, dw);
                    angular = sub(angular, mul(sub(plus, self.gyro()), 0.5));
                }
                for k in 0..3 {
                    system[k][j] = dv[k] + h * f[k] / self.mass;
                    system[k + 3][j] = dw[k] + h * angular[k];
                }
            }
            solve_pivot(&mut system, &mut rhs)?;
            self.v = add(v, [rhs[0], rhs[1], rhs[2]]);
            self.w = add(w, [rhs[3], rhs[4], rhs[5]]);
            return Ok(());
        }
        let drag = fluid.enabled().then(|| self.drag_box(fluid));
        if let Some(d) = &drag {
            // mjINT_IMPLICITFAST uses diagonal substitution for a simple
            // free joint whose origin and principal axes coincide with the body.
            let diagonal = !full
                && self.inertial.map_or(true, |(c, t)| {
                    c == [0.; 3] && t[0][1] == 0. && t[0][2] == 0. && t[1][2] == 0.
                });
            let mut dv = sub(self.v, state.stage_v);
            let mut system = ID;
            for j in 0..3 {
                let resistance = d.resistance(false, sub(state.stage_v, fluid.wind), ID[j]);
                for i in 0..3 {
                    if !diagonal || i == j {
                        system[i][j] += h * resistance[i] / self.mass;
                    }
                }
            }
            solve_pivot(&mut system, &mut dv)?;
            self.v = add(state.stage_v, dv);
        }
        let mut rhs = sub(self.w, w);
        let mut a = ID;
        for j in 0..3 {
            let mut diff = [0.; 3];
            if full {
                self.w = add(w, ID[j]);
                let plus = self.gyro();
                self.w = sub(w, ID[j]);
                diff = mul(sub(plus, self.gyro()), 0.5 * h);
            }
            if let Some(d) = &drag {
                diff = sub(diff, mul(self.inv(d.resistance(true, w, ID[j])), h));
            }
            for i in 0..3 {
                a[i][j] -= diff[i];
            }
        }
        solve_pivot(&mut a, &mut rhs)?;
        self.w = add(w, rhs);
        Ok(())
    }
}
