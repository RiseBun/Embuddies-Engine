// Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Rust adaptation of engine_forward.c, engine_core_smooth.c and engine_derivative.c.
// Scalar joint transmissions. Activation indices follow actuator order.
use super::*;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Site {
    body: usize,
    pos: V,
    axis: V,
}
#[derive(Deserialize)]
pub(super) struct Crank {
    crank: Site,
    slider: Site,
    rod: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Drive {
    pub(super) crank: Option<Crank>,
    pub(super) joint: usize,
    pub(super) gear: f64,
    pub(super) gain: V,
    pub(super) bias: V,
    pub(super) control: Option<[f64; 2]>,
    pub(super) force: Option<[f64; 2]>,
    #[serde(default)]
    dynamics: u8,
    tau: Option<f64>,
    activation: Option<[f64; 2]>,
    #[serde(default)]
    early: bool,
}
fn clip(x: f64, r: Option<[f64; 2]>) -> f64 {
    if let Some([a, b]) = r {
        x.clamp(a, b)
    } else {
        x
    }
}
impl Drive {
    pub(super) fn validate(&self, m: &Spec) -> R<()> {
        if self.crank.as_ref().map_or_else(
            || !m.joints.get(self.joint).is_some_and(|j| j.kind >= 2),
            |c| {
                c.rod <= 0.
                    || c.slider.body >= m.bodies.len()
                    || c.crank.body >= m.bodies.len()
                    || (dot(&c.slider.axis, &c.slider.axis) - 1.).abs() > 1e-9
                    || self.bias[2] != 0.
                    || self.gain[2] != 0.
            },
        ) || self.dynamics > 3
            || [self.control, self.force, self.activation]
                .iter()
                .flatten()
                .any(|r| r[0] >= r[1])
            || self.dynamics >= 2 && !self.tau.is_some_and(|x| x > 0.)
        {
            return Err("invalid joint drive");
        }
        Ok(())
    }
    fn next(&self, a: f64, da: f64, h: f64) -> f64 {
        let scale = if self.dynamics == 3 {
            let t = self.tau.unwrap();
            t * (1. - (-h / t).exp())
        } else {
            h
        };
        clip(a + da * scale, self.activation)
    }
}
pub(super) struct Output {
    pub force: Vec<f64>,
    pub derivative: Vec<f64>,
    pub da: Vec<f64>,
    pub scalar: Vec<f64>,
}
impl Model {
    pub(super) fn na(&self) -> usize {
        self.m.drives.iter().filter(|x| x.dynamics != 0).count()
    }
    pub(super) fn drives(&self, d: &Data, f: &Frames) -> R<Output> {
        if d.ctrl.len() != self.m.drives.len()
            || d.act.len() != self.na()
            || d.ctrl.iter().chain(&d.act).any(|x| !x.is_finite())
        {
            return Err("invalid control or activation");
        }
        let mut o = Output {
            force: vec![0.; self.coords.nv],
            derivative: vec![0.; self.coords.nv],
            da: vec![],
            scalar: vec![],
        };
        for (drv, &ctrl) in self.m.drives.iter().zip(&d.ctrl) {
            let u = clip(ctrl, drv.control);
            // mjd_actuator_vel uses current act or raw ctrl, even with actearly.
            let derivative_input = if drv.dynamics == 0 {
                ctrl
            } else {
                d.act[o.da.len()]
            };
            let input = if drv.dynamics == 0 {
                u
            } else {
                let a = d.act[o.da.len()];
                let da = if drv.dynamics == 1 {
                    u
                } else {
                    (u - a) / drv.tau.unwrap()
                };
                o.da.push(da);
                if drv.early {
                    drv.next(a, da, self.m.dt)
                } else {
                    a
                }
            };
            if let Some(c) = &drv.crank {
                // mj_transmission, mjTRN_SLIDERCRANK. Differentiate both the
                // site separation and the rotating slider axis, including broken rods.
                let world = |s: &Site| add(f.p[s.body], rot(f.q[s.body], s.pos));
                let a = world(&c.crank);
                let b = world(&c.slider);
                let axis = rot(f.q[c.slider.body], c.slider.axis);
                let v = sub(a, b);
                let av = dot(&v, &axis);
                let det = av * av + c.rod * c.rod - dot(&v, &v);
                let t = det.max(0.).sqrt();
                let h = if t > 0. { 1. - av / t } else { 1. };
                let dv = if t > 0. {
                    add(scale(axis, h), scale(v, 1. / t))
                } else {
                    axis
                };
                let da = scale(v, h);
                let ja = self.jac(f, c.crank.body, a);
                let jb = self.jac(f, c.slider.body, b);
                let jw = self.angular(f, c.slider.body);
                let x = [1., drv.gear * (av - t), 0.];
                let force = clip(dot(&drv.gain, &x) * input + dot(&drv.bias, &x), drv.force);
                o.scalar.push(force);
                for i in 0..o.force.len() {
                    o.force[i] += force
                        * drv.gear
                        * (dot(&dv, &sub(ja[i], jb[i])) + dot(&da, &cross(jw[i], axis)));
                }
                continue;
            }
            let (q, s, _, _) = self.coords.entries[drv.joint];
            let x = [1., drv.gear * d.q[q], drv.gear * d.v[s]];
            let f = clip(dot(&drv.gain, &x) * input + dot(&drv.bias, &x), drv.force);
            o.scalar.push(f);
            o.force[s] += drv.gear * f;
            o.derivative[s] += drv.gear * drv.gear * (drv.gain[2] * derivative_input + drv.bias[2]);
        }
        Ok(o)
    }
    pub(super) fn advance_act(&self, d: &mut Data, da: &[f64]) {
        for ((drv, a), &rate) in self
            .m
            .drives
            .iter()
            .filter(|x| x.dynamics != 0)
            .zip(&mut d.act)
            .zip(da)
        {
            *a = drv.next(*a, rate, self.m.dt)
        }
    }
}
