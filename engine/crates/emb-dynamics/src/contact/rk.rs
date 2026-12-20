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
    fn implicit_spin(&mut self, w: V, h: f64) -> Result<(), &'static str> {
        let mut rhs = sub(self.w, w);
        let mut a = ID;
        for j in 0..3 {
            self.w = add(w, ID[j]);
            let plus = self.gyro();
            self.w = sub(w, ID[j]);
            let diff = mul(sub(plus, self.gyro()), 0.5 * h);
            for i in 0..3 {
                a[i][j] -= diff[i];
            }
        }
        solve_pivot(&mut a, &mut rhs)?;
        self.w = add(w, rhs);
        Ok(())
    }
}
