//! Fixed-base articulated dynamics. SI, local joint axes, symmetric COM inertia.
//! One hinge or slider per link. Use contact::World for coupled rigid bodies.
pub mod camera;
mod collision;
pub mod contact;
pub mod convex;
pub mod inertia;
pub mod mimic;
pub mod pick;
pub mod session;
include!("equations.rs");
#[cfg(test)]
include!("tree_regression.rs");
include!("tracking.rs");
include!("device_link.rs");
fn trig(q: f64) -> (f64, f64) {
    q.sin_cos()
}
fn root64(x: f64) -> f64 {
    x.sqrt()
}
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub q: Vec<f64>,
    pub v: Vec<f64>,
    pub tick: u64,
}
#[derive(Clone)]
pub struct Model {
    sections: std::sync::Arc<[f64]>,
    fluid: Fluid,
    tendons: std::sync::Arc<[f64]>,
    integrator: Integrator,
    pattern: MassPattern,
    links: Vec<Link>,
    dt: f64,
    gravity: V,
}
impl Model {
    pub fn new(links: Vec<Link>, dt: f64, gravity: V) -> Result<Self, &'static str> {
        Self::with_virtual_axes(links, dt, gravity, &[])
    }
    /// Internal axes of a compound body have no separate inertia. Only the
    /// final frame carries physical mass, so no fictitious armature is added.
    pub fn with_virtual_axes(
        mut links: Vec<Link>,
        dt: f64,
        gravity: V,
        virtuals: &[usize],
    ) -> Result<Self, &'static str> {
        for &i in virtuals {
            let Some(l) = links.get(i) else {
                return Err("invalid internal axis");
            };
            if l.mass != 0.
                || l.inertia != [[0.; 3]; 3]
                || l.com != [0.; 3]
                || l.coupled.is_some()
                || links.get(i + 1).and_then(|x| x.parent) != Some(i)
            {
                return Err("invalid internal axis");
            }
        }
        if links.len() > 64 || !(dt > 0. && dt <= 0.1) || !gravity.iter().all(|x| x.is_finite()) {
            return Err("invalid model");
        }
        for (i, l) in links.iter().enumerate() {
            if let Some(j) = l.coupled {
                if j >= i
                    || links[j].coupled.is_some()
                    || links[j].limits != l.limits
                    || links[j].limit_response != l.limit_response
                    || links[j].home != l.home
                    || links[j].slide != l.slide
                {
                    return Err("invalid coupled joint pair");
                }
            }
        }
        for (i, l) in links.iter_mut().enumerate() {
            let norm = dot(l.axis, l.axis).sqrt();
            let qnorm = l.rest.iter().map(|x| x * x).sum::<f64>().sqrt();
            let mut inertia = l.inertia.concat();
            if l.input
                .is_some_and(|a| a[1] >= a[2] || !a.iter().all(|x| x.is_finite()))
                || !l.gravcomp.is_finite()
                || !qnorm.is_finite()
                || qnorm < 1e-10
                || !inertia.iter().all(|x| x.is_finite())
                || (0..3).any(|i| (0..3).any(|j| (l.inertia[i][j] - l.inertia[j][i]).abs() > 1e-10))
                || (!virtuals.contains(&i) && solve(&mut inertia, &mut [0.; 3], 3).is_err())
                || l.parent.is_some_and(|p| p >= i)
                || norm < 1e-10
                || !norm.is_finite()
                || !l
                    .offset
                    .iter()
                    .chain(&l.com)
                    .chain(&l.limits)
                    .all(|x| x.is_finite())
                || (!virtuals.contains(&i) && !(l.mass.is_finite() && l.mass > 0.))
                || ![l.damping, l.kp, l.armature]
                    .iter()
                    .all(|x| x.is_finite() && *x >= 0.)
                || !l.home.is_finite()
                || l.home < l.limits[0]
                || l.home > l.limits[1]
                || !l.kd.is_finite()
                || l.kd < 0.
                || !l.effort.is_finite()
                || l.effort <= 0.
                || l.limits[0] >= l.limits[1]
                || l.limit_response.is_some_and(|[time, ratio]| {
                    !time.is_finite()
                        || time < 2. * dt
                        || !ratio.is_finite()
                        || ratio < 0.5
                        || !(1. / (time * time)).is_finite()
                })
            {
                return Err("invalid link or parent order");
            }
            l.rest = l.rest.map(|x| x / qnorm);
            l.axis = mul(l.axis, 1. / norm);
        }
        let model = Self {
            fluid: Fluid::default(),
            sections: Default::default(),
            tendons: Default::default(),
            integrator: Integrator::Euler,
            pattern: MassPattern::new(&links),
            links,
            dt,
            gravity,
        };
        if !virtuals.is_empty() {
            let n = model.links.len();
            let s = model.zero();
            let mut m = vec![0.; model.pattern.words];
            let mut b = vec![0.; n];
            model
                .equations()
                .assemble(&s.q, &s.v, &mut vec![model.root(); n], &mut m, &mut b);
            model.pattern.factor(&mut m, n)?;
        }
        Ok(model)
    }
    /// Number of f64 values in the packed articulated mass factor.
    pub fn mass_storage_len(&self) -> usize {
        self.pattern.words
    }
    pub fn with_integrator(mut self, mode: Integrator) -> Self {
        self.integrator = mode;
        self
    }
    pub fn integrator(&self) -> Integrator {
        self.integrator
    }
    pub fn zero(&self) -> State {
        State {
            q: self.links.iter().map(|l| l.home).collect(),
            v: vec![0.; self.links.len()],
            tick: 0,
        }
    }
    pub fn advance(
        &self,
        state: &mut State,
        ctrl: &[f64],
        steps: usize,
    ) -> Result<(), &'static str> {
        self.integrate(state, ctrl, None, steps, |m, _, q, v, f, l, scratch| {
            m.position(q, v, f, l, scratch, ctrl, None)
        })
    }
    fn equations(&self) -> Equations<'_> {
        Equations {
            sections: &self.sections,
            fluid: self.fluid,
            tendons: &self.tendons,
            integrator: self.integrator,
            pattern: &self.pattern,
            links: &self.links,
            dt: self.dt,
            gravity: self.gravity,
        }
    }
    fn root(&self) -> Frame {
        self.equations().root()
    }
    fn frames(&self, next: &State, f: &mut [Frame]) {
        self.equations().frames(&next.q, &next.v, f)
    }
    /// Unconstrained drive effort, excluding passive damping and contacts.
    /// Jacobian columns are expressed in world axes, linear then angular.
    pub fn evaluate(
        &self,
        state: &State,
        acc: &[f64],
        link: usize,
        point: V,
    ) -> Result<(V, R, Vec<[f64; 6]>, Vec<f64>), &'static str> {
        let n = self.links.len();
        if link >= n
            || state.q.len() != n
            || state.v.len() != n
            || acc.len() != n
            || !state
                .q
                .iter()
                .chain(&state.v)
                .chain(acc)
                .chain(&point)
                .all(|x| x.is_finite())
        {
            return Err("invalid dynamics query");
        }
        let mut f = vec![self.root(); n];
        let tau = self
            .equations()
            .inverse_tree(&state.q, &state.v, acc, &mut f);
        let p = add(f[link].p, rotate(f[link].r, point));
        let mut jac = vec![[0.; 6]; n];
        let mut k = Some(link);
        while let Some(i) = k {
            let a = f[i].axis;
            let (v, w) = if self.links[i].slide {
                (a, [0.; 3])
            } else {
                (cross(a, sub(p, f[i].p)), a)
            };
            jac[i] = [v[0], v[1], v[2], w[0], w[1], w[2]];
            k = self.links[i].parent;
        }
        Ok((p, f[link].r, jac, tau))
    }
    fn integrate(
        &self,
        state: &mut State,
        ctrl: &[f64],
        effort: Option<&[f64]>,
        steps: usize,
        mut drift: impl FnMut(
            &Equations,
            usize,
            &mut [f64],
            &mut [f64],
            &mut [Frame],
            &mut [f64],
            &mut [f64],
        ) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let n = self.links.len();
        if steps == 0
            || steps > 100000
            || state.tick.checked_add(steps as u64).is_none()
            || ctrl.len() != n
            || effort.is_some_and(|u| u.len() != n || !u.iter().all(|x| x.is_finite()))
            || state.q.len() != n
            || state.v.len() != n
            || !ctrl
                .iter()
                .chain(&state.q)
                .chain(&state.v)
                .all(|x| x.is_finite())
        {
            return Err("invalid control or state");
        }
        let mut next = state.clone();
        let mut f = vec![self.root(); n];
        let mut m = vec![0.; self.pattern.words];
        let mut b = vec![0.; n];
        let equations = self.equations();
        for _ in 0..steps {
            equations.step(
                &mut next.q,
                &mut next.v,
                ctrl,
                effort,
                &mut f,
                &mut m,
                &mut b,
                |stage, q, v, f, m, b| drift(&equations, stage, q, v, f, m, b),
            )?;
            next.tick += 1;
        }
        *state = next;
        Ok(())
    }
}
pub fn batch(
    models: &[Model],
    states: &mut [State],
    controls: &[Vec<f64>],
    steps: usize,
    workers: usize,
) -> Result<(), &'static str> {
    batch_drive(models, states, controls, None, steps, workers)
}
pub fn batch_drive(
    models: &[Model],
    states: &mut [State],
    controls: &[Vec<f64>],
    efforts: Option<&[Vec<f64>]>,
    steps: usize,
    workers: usize,
) -> Result<(), &'static str> {
    let n = models.len();
    if efforts.is_some_and(|f| f.len() != n) {
        return Err("invalid effort batch");
    }
    if n == 0 || states.len() != n || controls.len() != n || !(1..=64).contains(&workers) {
        return Err("invalid batch");
    }
    let mut next = states.to_vec();
    let chunk = n.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut tasks = vec![];
        for (i, part) in next.chunks_mut(chunk).enumerate() {
            let mut work = move || {
                part.iter_mut().enumerate().try_for_each(|(j, s)| {
                    let k = i * chunk + j;
                    models[k].integrate(
                        s,
                        &controls[k],
                        efforts.map(|e| e[k].as_slice()),
                        steps,
                        |m, _, q, v, f, l, scratch| {
                            m.position(
                                q,
                                v,
                                f,
                                l,
                                scratch,
                                &controls[k],
                                efforts.map(|e| e[k].as_slice()),
                            )
                        },
                    )
                })
            };
            if chunk == n {
                return work();
            }
            tasks.push(scope.spawn(work));
        }
        for t in tasks {
            t.join().map_err(|_| "worker panicked")??;
        }
        Ok(())
    })?;
    states.clone_from_slice(&next);
    Ok(())
}
