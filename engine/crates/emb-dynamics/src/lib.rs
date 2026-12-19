//! Fixed-base articulated dynamics. SI, local joint axes, symmetric COM inertia.
//! One hinge or slider per link. Use contact::World for coupled rigid bodies.
pub mod camera;
mod collision;
pub mod contact;
pub mod convex;
pub mod pick;
pub mod session;
type V = [f64; 3];
type R = [V; 3];
const ID: R = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
fn add(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn mul(a: V, k: f64) -> V {
    a.map(|x| x * k)
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn rotate(r: R, v: V) -> V {
    add(add(mul(r[0], v[0]), mul(r[1], v[1])), mul(r[2], v[2]))
}
fn spin(axis: V, q: f64, v: V) -> V {
    let (s, c) = q.sin_cos();
    add(
        add(mul(v, c), mul(cross(axis, v), s)),
        mul(axis, dot(axis, v) * (1. - c)),
    )
}
#[derive(Clone, Debug)]
pub struct Link {
    pub parent: Option<usize>,
    pub slide: bool,
    pub offset: V,
    pub axis: V,
    pub com: V,
    pub mass: f64,
    pub rest: [f64; 4],
    pub gravcomp: f64,
    pub inertia: R,
    pub armature: f64,
    pub damping: f64,
    pub kp: f64,
    pub home: f64,
    pub kd: f64,
    pub effort: f64,
    pub coupled: Option<usize>,
    pub limits: [f64; 2],
}
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub q: Vec<f64>,
    pub v: Vec<f64>,
    pub tick: u64,
}
#[derive(Clone, Copy)]
struct Frame {
    p: V,
    r: R,
    axis: V,
    w: V,
    alpha: V,
    a: V,
}
impl Frame {
    fn at(&self, d: V) -> V {
        add(
            self.a,
            add(cross(self.alpha, d), cross(self.w, cross(self.w, d))),
        )
    }
}
#[derive(Clone)]
pub struct Model {
    links: Vec<Link>,
    dt: f64,
    gravity: V,
}
impl Model {
    pub fn new(mut links: Vec<Link>, dt: f64, gravity: V) -> Result<Self, &'static str> {
        if links.len() > 64 || !(dt > 0. && dt <= 0.1) || !gravity.iter().all(|x| x.is_finite()) {
            return Err("invalid model");
        }
        for (i, l) in links.iter().enumerate() {
            if let Some(j) = l.coupled {
                if j >= i
                    || links[j].coupled.is_some()
                    || links[j].limits != l.limits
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
            if !l.gravcomp.is_finite()
                || !qnorm.is_finite()
                || qnorm < 1e-10
                || !inertia.iter().all(|x| x.is_finite())
                || (0..3).any(|i| (0..3).any(|j| (l.inertia[i][j] - l.inertia[j][i]).abs() > 1e-10))
                || solve(&mut inertia, &mut [0.; 3], 3).is_err()
                || l.parent.is_some_and(|p| p >= i)
                || norm < 1e-10
                || !norm.is_finite()
                || !l
                    .offset
                    .iter()
                    .chain(&l.com)
                    .chain(&l.limits)
                    .all(|x| x.is_finite())
                || ![l.mass].iter().all(|x| x.is_finite() && *x > 0.)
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
            {
                return Err("invalid link or parent order");
            }
            l.rest = l.rest.map(|x| x / qnorm);
            l.axis = mul(l.axis, 1. / norm);
        }
        Ok(Self { links, dt, gravity })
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
        self.integrate(state, ctrl, None, steps, |_, _, _| Ok(()))
    }
    fn root(&self) -> Frame {
        Frame {
            p: [0.; 3],
            r: ID,
            axis: [0.; 3],
            w: [0.; 3],
            alpha: [0.; 3],
            a: mul(self.gravity, -1.),
        }
    }
    fn frames(&self, next: &State, f: &mut [Frame]) {
        let root = self.root();
        for (i, l) in self.links.iter().enumerate() {
            let q = next.q[i];
            let v = next.v[i];
            let parent = l.parent.map_or(root, |p| f[p]);
            let [w, x, y, z] = l.rest;
            let u = [x, y, z];
            let rest = ID.map(|e| {
                rotate(
                    parent.r,
                    add(e, mul(cross(u, add(cross(u, e), mul(e, w))), 2.)),
                )
            });
            let axis = rotate(rest, l.axis);
            let mut d = rotate(parent.r, l.offset);
            if l.slide {
                d = add(d, mul(axis, q))
            }
            let mut t = Frame {
                axis,
                r: rest,
                p: add(parent.p, d),
                a: parent.at(d),
                ..parent
            };
            let conv = cross(parent.w, mul(axis, v));
            if l.slide {
                t.a = add(t.a, mul(conv, 2.))
            } else {
                t.r = rest.map(|e| spin(axis, q, e));
                t.w = add(t.w, mul(axis, v));
                t.alpha = add(t.alpha, conv);
            }
            f[i] = t;
        }
    }
    fn assemble(&self, next: &State, f: &mut [Frame], m: &mut [f64], b: &mut [f64]) {
        let n = self.links.len();
        m.fill(0.);
        self.frames(next, f);
        for (i, l) in self.links.iter().enumerate() {
            let t = f[i];
            let c = rotate(t.r, l.com);
            let center = add(t.p, c);
            let inertia = |x: V| rotate(t.r, rotate(l.inertia, t.r.map(|e| dot(e, x))));
            let force = mul(add(t.at(c), mul(self.gravity, l.gravcomp)), l.mass);
            let torque = add(inertia(t.alpha), cross(t.w, inertia(t.w)));
            m[i * n + i] += l.armature;
            b[i] = 0.;
            // Project each COM wrench and spatial inertia onto ancestor Jacobians.
            let jac = |j: usize| {
                if self.links[j].slide {
                    (f[j].axis, [0.; 3])
                } else {
                    (cross(f[j].axis, sub(center, f[j].p)), f[j].axis)
                }
            };
            let mut row = Some(i);
            while let Some(j) = row {
                let (u, w) = jac(j);
                let iw = inertia(w);
                b[j] -= dot(u, force) + dot(w, torque);
                let mut col = row;
                while let Some(k) = col {
                    let (x, y) = jac(k);
                    m[j * n + k] += l.mass * dot(u, x) + dot(iw, y);
                    col = self.links[k].parent;
                }
                row = self.links[j].parent;
            }
        }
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
        let mut m = vec![0.; n * n];
        let mut b = vec![0.; n];
        self.assemble(state, &mut f, &mut m, &mut b);
        let tau = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| m[i.max(j) * n + i.min(j)] * acc[j])
                    .sum::<f64>()
                    - b[i]
            })
            .collect();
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
        mut contact: impl FnMut(&[Frame], &[f64], &mut [f64]) -> Result<(), &'static str>,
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
        let mut m = vec![0.; n * n];
        let mut b = vec![0.; n];
        let h = self.dt;
        for _ in 0..steps {
            self.assemble(&next, &mut f, &mut m, &mut b);
            for (i, l) in self.links.iter().enumerate() {
                let v = next.v[i];
                let target = ctrl[l.coupled.unwrap_or(i)].clamp(l.limits[0], l.limits[1]);
                let drive = l.kp * (target - next.q[i]) - l.kd * v + effort.map_or(0., |u| u[i]);
                b[i] += drive.clamp(-l.effort, l.effort) - l.damping * v;
                m[i * n + i] += h * (l.damping + if drive.abs() < l.effort { l.kd } else { 0. });
            }
            // Eliminate unit-ratio mimic coordinates using P^T M P and P^T b.
            // Keep a dummy diagonal for followers so the factor remains full size.
            for (i, l) in self.links.iter().enumerate() {
                if let Some(j) = l.coupled {
                    b[j] += b[i];
                    b[i] = 0.;
                    m[j * n + j] += m[i * n + i] + 2. * m[i * n + j];
                    for k in 0..n {
                        if k == i {
                            continue;
                        }
                        let src = i.max(k) * n + i.min(k);
                        if k != j {
                            m[j.max(k) * n + j.min(k)] += m[src];
                        }
                        m[src] = 0.;
                    }
                    m[i * n + i] = 1.;
                }
            }
            solve(&mut m, &mut b, n)?;
            for i in 0..n {
                next.v[i] += h * b[i];
            }
            contact(&f, &m, &mut next.v)?;
            for (i, l) in self.links.iter().enumerate() {
                if let Some(j) = l.coupled {
                    next.v[i] = next.v[j];
                    next.q[i] = next.q[j];
                }
            }
            for (i, l) in self.links.iter().enumerate() {
                next.q[i] += h * next.v[i];
                if !next.v[i].is_finite() || !next.q[i].is_finite() {
                    return Err("unstable integration");
                }
                let clipped = next.q[i].clamp(l.limits[0], l.limits[1]);
                if clipped != next.q[i] {
                    next.q[i] = clipped;
                    next.v[i] = 0.;
                }
            }
            next.tick += 1;
        }
        *state = next;
        Ok(())
    }
}
// Cholesky solve in place using only the lower triangle.
fn solve(m: &mut [f64], b: &mut [f64], n: usize) -> Result<(), &'static str> {
    for i in 0..n {
        for j in 0..=i {
            let mut x = m[i * n + j];
            for k in 0..j {
                x -= m[i * n + k] * m[j * n + k]
            }
            m[i * n + j] = if i == j {
                if x <= 0. || !x.is_finite() {
                    return Err("singular mass matrix");
                }
                x.sqrt()
            } else {
                x / m[j * n + j]
            };
        }
        for j in 0..i {
            b[i] -= m[i * n + j] * b[j]
        }
        b[i] /= m[i * n + i];
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            b[i] -= m[j * n + i] * b[j]
        }
        b[i] /= m[i * n + i];
    }
    Ok(())
}
pub fn batch(
    models: &[Model],
    states: &mut [State],
    controls: &[Vec<f64>],
    steps: usize,
    workers: usize,
) -> Result<(), &'static str> {
    let n = models.len();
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
                    models[k].advance(s, &controls[k], steps)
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
