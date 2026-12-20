//! Two-way rigid/robot impulses. Contact reactions use the articulated
//! L^T D L factors from the current velocity update, including damping.
#[cfg(not(target_arch = "nvptx64"))]
mod motion;
pub mod policy;
#[cfg(not(target_arch = "nvptx64"))]
pub use motion::Motion;
#[cfg(not(target_arch = "nvptx64"))]
pub mod tactile;
use super::{
    collision::{hits, Shape},
    *,
};
#[derive(Clone, Debug)]
#[cfg_attr(target_arch = "nvptx64", derive(Copy, Default))]
pub struct Body {
    pub link: Option<usize>,
    pub sphere: bool,
    #[cfg(not(target_arch = "nvptx64"))]
    pub hull: Option<std::sync::Arc<crate::convex::Hull>>,
    #[cfg(target_arch = "nvptx64")]
    pub hull: Option<crate::convex::Hull>,
    /// Optional local center and full inertia about it. v is COM velocity.
    pub inertial: Option<(V, R)>,
    pub half: V,
    pub mass: f64,
    pub friction: f64,
    pub p: V,
    pub quat: [f64; 4],
    pub v: V,
    pub w: V,
}
pub(crate) fn basis([s, x, y, z]: [f64; 4]) -> R {
    let u = [x, y, z];
    ID.map(|e| add(e, mul(cross(u, add(cross(u, e), mul(e, s))), 2.)))
}
fn normalize(q: &mut [f64; 4]) -> Result<(), &'static str> {
    let len = root64(q.iter().map(|x| x * x).sum::<f64>());
    if !len.is_finite() || len < 1e-10 {
        return Err("invalid orientation");
    }
    for v in q {
        *v /= len
    }
    Ok(())
}
/// World-frame [Fx,Fy,Fz,Tx,Ty,Tz] about the center of mass, in N and N m.
pub type Wrench = [f64; 6];

impl Body {
    fn drag_box(&self, fluid: Fluid) -> DragBox {
        let t = self.inertial.map_or_else(
            || {
                let d = self.inertia();
                core::array::from_fn(|i| mul(ID[i], d[i]))
            },
            |(_, t)| t,
        );
        fluid.drag(self.mass, t, basis(self.quat))
    }
    fn acceleration(
        &self,
        gravity: V,
        loads: &[Wrench],
        i: usize,
        m: &Equations,
        stage: Option<&RkBody>,
    ) -> (V, V) {
        if m.fluid.enabled() {
            let (v, w) = stage.map_or((self.v, self.w), |s| (s.stage_v, s.stage_w));
            let [x, y, z, a, b, c] = loads.get(i).copied().unwrap_or([0.; 6]);
            let (df, dt) = self.fluid_wrench(m, i, v, w, None);
            let force = add([x, y, z], df);
            let torque = add([a, b, c], dt);
            return (add(gravity, mul(force, 1. / self.mass)), self.inv(torque));
        }
        if loads.is_empty() {
            return (gravity, [0.; 3]);
        }
        let [x, y, z, a, b, c] = loads[i];
        let torque = [a, b, c];
        let alpha = if torque == [0.; 3] {
            [0.; 3]
        } else {
            self.inv(torque)
        };
        (add(gravity, mul([x, y, z], 1. / self.mass)), alpha)
    }

    fn shape(&self, f: &[Frame]) -> Shape {
        let mut s = Shape {
            p: self.p,
            r: basis(self.quat),
            half: self.half,
            sphere: self.sphere,
            hull: self.hull.clone(),
        };
        if let Some(i) = self.link {
            s.p = add(f[i].p, rotate(f[i].r, s.p));
            s.r = s.r.map(|e| rotate(f[i].r, e))
        }
        s
    }
    fn center(&self) -> V {
        self.inertial
            .map_or(self.p, |(c, _)| add(self.p, rotate(basis(self.quat), c)))
    }
    fn inertia(&self) -> V {
        if self.hull.as_ref().is_some_and(|h| h.cylinder) {
            let r2 = self.half[0] * self.half[0];
            let xy = self.mass * (r2 / 4. + (self.half[2] * self.half[2]) / 3.);
            return [xy, xy, self.mass * r2 / 2.];
        }
        if self.sphere {
            return [0.4 * self.mass * (self.half[0] * self.half[0]); 3];
        }
        core::array::from_fn(|i| {
            self.mass
                * ((self.half[(i + 1) % 3] * self.half[(i + 1) % 3])
                    + (self.half[(i + 2) % 3] * self.half[(i + 2) % 3]))
                / 3.
        })
    }
    fn inverse_local(&self, mut x: V) -> V {
        if let Some((_, inertia)) = self.inertial {
            let mut m: [f64; 9] = core::array::from_fn(|i| inertia[i / 3][i % 3]);
            if solve(&mut m, &mut x, 3).is_err() {
                return [f64::NAN; 3];
            }
            x
        } else {
            let inertia = self.inertia();
            core::array::from_fn(|i| x[i] / inertia[i])
        }
    }
    fn inv(&self, x: V) -> V {
        let r = basis(self.quat);
        rotate(r, self.inverse_local(r.map(|e| dot(x, e))))
    }

    // Torque-free drift after all impulses have been applied. In body axes,
    // p' = p x I^-1 p. Implicit midpoint preserves both quadratic invariants
    // (|p|^2 and kinetic energy). The matching Cayley rotation transports p
    // to the new body frame while leaving world angular momentum unchanged.
    fn drift_rotation(&mut self, h: f64) -> Result<(), &'static str> {
        if self.w == [0.; 3] {
            return Ok(());
        }
        let r = basis(self.quat);
        let omega = r.map(|e| dot(e, self.w));
        let p = if let Some((_, tensor)) = self.inertial {
            rotate(tensor, omega)
        } else {
            let d = self.inertia();
            core::array::from_fn(|i| d[i] * omega[i])
        };
        let norm2 = dot(p, p);
        if !norm2.is_finite() {
            return Err("invalid angular momentum");
        }
        // Retry only the rotational drift, never the actuator or contact kick.
        let mut count = 1;
        while count <= 256 {
            let half = h * 0.5 / count as f64;
            let mut q = self.quat;
            let mut start = p;
            let mut done = true;
            for _ in 0..count {
                let mut mid = start;
                let mut accepted = false;
                for _ in 0..16 {
                    let speed = self.inverse_local(mid);
                    let a = mul(speed, half);
                    if !(dot(a, a) <= 0.00390625) {
                        break;
                    }
                    let next = add(start, cross(mid, a));
                    let residual = sub(next, mid);
                    if dot(residual, residual) <= norm2 * 1e-28 {
                        // Right multiplication by normalized (1, h*w_mid/2).
                        let [s, x, y, z] = q;
                        let u = [x, y, z];
                        let v = add(u, add(mul(a, s), cross(u, a)));
                        q = [s - dot(u, a), v[0], v[1], v[2]];
                        normalize(&mut q)?;
                        start = add(start, mul(cross(mid, a), 2.));
                        accepted = true;
                        break;
                    }
                    mid = next;
                }
                if !accepted {
                    done = false;
                    break;
                }
            }
            if done {
                self.quat = q;
                self.w = rotate(basis(q), self.inverse_local(start));
                return Ok(());
            }
            count *= 2;
        }
        Err("rigid rotation did not converge; reduce the timestep")
    }
    fn gyro(&self) -> V {
        let r = basis(self.quat);
        let w = r.map(|a| dot(a, self.w));
        let momentum = if let Some((_, tensor)) = self.inertial {
            rotate(tensor, w)
        } else {
            let d = self.inertia();
            core::array::from_fn(|i| w[i] * d[i])
        };
        rotate(r, self.inverse_local(cross(momentum, w)))
    }
    #[cfg(test)]
    fn integrate(&mut self, h: f64) -> Result<(), &'static str> {
        self.drift(h, false)
    }
    fn drift(&mut self, h: f64, euler: bool) -> Result<(), &'static str> {
        let center = self.center();
        if euler {
            let speed = root64(dot(self.w, self.w));
            if !(speed * h < 1e6) {
                return Err("invalid Euler rotation");
            }
            if speed > 0. {
                let (s, c) = trig(0.5 * h * speed);
                let [x, y, z] = mul(self.w, s / speed);
                self.quat = product([c, x, y, z], self.quat);
                normalize(&mut self.quat)?;
            }
        } else {
            self.drift_rotation(h)?;
        }
        self.p = add(center, mul(self.v, h));
        if let Some((c, _)) = self.inertial {
            self.p = sub(self.p, rotate(basis(self.quat), c))
        }
        if !self
            .p
            .iter()
            .chain(&self.w)
            .chain(&self.v)
            .all(|x| x.is_finite())
        {
            return Err("invalid rigid state");
        }
        Ok(())
    }
}
#[derive(Clone, Debug)]
#[cfg_attr(target_arch = "nvptx64", derive(Copy, Default))]
pub struct Contact {
    pub a: usize,
    pub b: usize,
    pub point: V,
    pub normal: V,
    pub depth: f64,
    pub impulse: V,
}
/// Local geometry placement. Several collision cells can share one authored
/// part; all parts of a free assembly share one dynamic state and COM.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(target_arch = "nvptx64", derive(Default))]
pub struct Mount {
    pub contype: u32,
    pub conaffinity: u32,
    pub exclusion_mask: u32,
    pub normal_only: bool,
    pub owner: usize,
    pub part: usize,
    pub exclude_link: Option<usize>,
    pub offset: V,
    pub quat: [f64; 4],
}
/// Per authored part, in world axes. Offset zero is the first completed substep.
/// Contact time counts solver manifolds, including zero-impulse contacts.
#[cfg(not(target_arch = "nvptx64"))]
#[derive(Clone, Debug, Default)]
pub struct PartInterval {
    pub impulse: [f64; 3],
    pub normal_impulse: f64,
    pub first: Option<u32>,
    pub active_steps: u32,
    last: Option<u32>,
}

#[cfg(not(target_arch = "nvptx64"))]
impl PartInterval {
    fn add(&mut self, step: u32, impulse: [f64; 3], sign: f64) -> Result<(), &'static str> {
        self.first.get_or_insert(step);
        if self.last != Some(step) {
            self.active_steps += 1;
            self.last = Some(step);
        }
        for (sum, x) in self.impulse.iter_mut().zip(impulse) {
            *sum += sign * x;
            if !sum.is_finite() {
                return Err("contact integral overflow");
            }
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "nvptx64"))]
type SceneList<T, const N: usize = MAX_COLLIDERS> = Vec<T>;
#[cfg(not(target_arch = "nvptx64"))]
fn mounted_shapes(bodies: &[Body], mounts: &[Mount], frames: &[Frame]) -> Vec<Shape> {
    let mut result = Vec::with_capacity(bodies.len());
    place(bodies, mounts, frames, &mut result);
    result
}
fn place(bodies: &[Body], mounts: &[Mount], frames: &[Frame], out: &mut SceneList<Shape>) {
    // Cached entries belong only to this immutable topology and dispatch.
    let reuse = out.len() == bodies.len();
    if !reuse {
        out.clear()
    }
    for (i, (b, m)) in bodies.iter().zip(mounts).enumerate() {
        let root = &bodies[m.owner];
        if reuse && root.mass == 0. && root.link.is_none() {
            continue;
        }
        let mut shape = b.shape(frames);
        if root.mass > 0. {
            let r = basis(root.quat);
            shape.p = add(root.p, rotate(r, m.offset));
            shape.r = basis(m.quat).map(|e| rotate(r, e));
        }
        if reuse {
            out[i] = shape
        } else {
            out.push(shape)
        }
    }
}
#[cfg(not(target_arch = "nvptx64"))]
#[derive(Clone)]
pub struct World {
    pub(crate) model: Model,
    pub state: State,
    bodies: Vec<Body>,
    mounts: std::sync::Arc<[Mount]>,
    pub contacts: Vec<Contact>,
    compliance: Response,
    pins: std::sync::Arc<[Equality]>,
    max_friction: bool,
    impratio: f64,
    euler: bool,
}
#[cfg_attr(target_arch = "nvptx64", derive(Clone, Copy, Default))]
struct Row {
    j: Vec<f64>,
    delta: Vec<f64>,
    dir: V,
    arms: [V; 2],
    angular: [V; 2],
    den: f64,
}
#[cfg_attr(target_arch = "nvptx64", derive(Clone, Copy, Default))]
struct Constraint {
    rows: [Row; 3],
    island: usize,
    tangent_step: f64,
    pyramid: Pyramid,
    lambda: V,
    mu: f64,
    bias: f64,
    softness: f64,
    hit: Contact,
}
fn backsolve(model: &Equations, l: &[f64], mut x: Vec<f64>) -> Vec<f64> {
    model.pattern.apply(l, &mut x);
    x
}
impl Row {
    fn new(model: &Equations, f: &[Frame], l: &[f64], pair: [&Body; 2], p: V, dir: V) -> Self {
        let mut j = vec![0.; f.len()];
        let mut den = 0.;
        let mut arms = [[0.; 3]; 2];
        let mut angular = arms;
        for (i, b) in pair.iter().enumerate() {
            let d = if i == 0 { mul(dir, -1.) } else { dir };
            if b.mass > 0. {
                arms[i] = cross(sub(p, b.center()), d);
                angular[i] = b.inv(arms[i]);
                den += 1. / b.mass + dot(arms[i], angular[i]);
            }
            let mut idx = b.link;
            while let Some(k) = idx {
                let link = &model.links[k];
                let axis = f[k].axis;
                j[link.coupled.unwrap_or(k)] += dot(
                    d,
                    if link.slide {
                        axis
                    } else {
                        cross(axis, sub(p, f[k].p))
                    },
                );
                idx = link.parent;
            }
        }
        let delta = backsolve(model, l, j.clone());
        den += delta.iter().zip(j.iter()).map(|(x, y)| x * y).sum::<f64>();
        Self {
            j,
            delta,
            dir,
            arms,
            angular,
            den,
        }
    }
    // Remove the full external velocity kick when evaluating the
    // pre-step damping target, including torque at the contact arm.
    fn free_acceleration(
        &self,
        bodies: &[Body],
        pair: [usize; 2],
        gravity: V,
        loads: &[Wrench],
        m: &Equations,
        rk: &[RkBody],
    ) -> f64 {
        if loads.is_empty() && !m.fluid.enabled() {
            return dot(self.dir, gravity)
                * ((bodies[pair[1]].mass > 0.) as u8 as f64
                    - (bodies[pair[0]].mass > 0.) as u8 as f64);
        }
        let mut a = 0.;
        for (side, i) in pair.into_iter().enumerate() {
            if bodies[i].mass > 0. {
                let (linear, angular) = bodies[i].acceleration(gravity, loads, i, m, rk.get(i));
                a += dot(self.arms[side], angular)
                    + dot(self.dir, linear) * if side == 0 { -1. } else { 1. };
            }
        }
        a
    }
    fn speed(&self, bodies: &[Body], pair: [usize; 2], v: &[f64]) -> f64 {
        let mut x = self.j.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
        for (i, k) in pair.into_iter().enumerate() {
            let b = &bodies[k];
            if b.mass > 0. {
                x += dot(self.arms[i], b.w) + dot(self.dir, b.v) * if i == 0 { -1. } else { 1. }
            }
        }
        x
    }
    fn apply(&self, bodies: &mut [Body], pair: [usize; 2], v: &mut [f64], lambda: f64) {
        for (a, b) in v.iter_mut().zip(self.delta.iter()) {
            *a += lambda * b
        }
        for (i, k) in pair.into_iter().enumerate() {
            let b = &mut bodies[k];
            if b.mass > 0. {
                b.w = add(b.w, mul(self.angular[i], lambda));
                b.v = add(
                    b.v,
                    mul(self.dir, if i == 0 { -lambda } else { lambda } / b.mass),
                );
            }
        }
    }
}
#[cfg(not(target_arch = "nvptx64"))]
impl World {
    pub fn new(model: Model, mut bodies: Vec<Body>) -> Result<Self, &'static str> {
        if bodies.len() > MAX_COLLIDERS {
            return Err("too many colliders");
        }
        for b in &mut bodies {
            if !b
                .p
                .iter()
                .chain(&b.v)
                .chain(&b.w)
                .chain(&b.half)
                .chain([&b.mass, &b.friction])
                .all(|x| x.is_finite())
                || b.half.iter().any(|x| *x <= 0.)
                || b.mass < 0.
                || b.friction < 0.
                || b.link
                    .is_some_and(|k| k >= model.links.len() || b.mass != 0.)
                || (b.mass == 0. && (b.v != [0.; 3] || b.w != [0.; 3]))
            {
                return Err("invalid collider");
            }
            if let Some((c, t)) = b.inertial {
                if !c.iter().chain(t.iter().flatten()).all(|x| x.is_finite())
                    || (0..3).any(|i| (0..3).any(|j| (t[i][j] - t[j][i]).abs() > 1e-9))
                    || solve(&mut t.concat(), &mut [0.; 3], 3).is_err()
                {
                    return Err("invalid collider inertia");
                }
            }
            if let Some(h) = &b.hull {
                if b.sphere {
                    return Err("ambiguous shape");
                }
                for p in &h.points {
                    for i in 0..3 {
                        b.half[i] = b.half[i].max(p[i].abs())
                    }
                }
            }
            normalize(&mut b.quat)?;
        }
        Ok(Self {
            mounts: (0..bodies.len())
                .map(|i| Mount {
                    owner: i,
                    part: i,
                    contype: 1,
                    conaffinity: 1,
                    exclusion_mask: 0,
                    normal_only: false,
                    exclude_link: None,
                    offset: [0.; 3],
                    quat: [1., 0., 0., 0.],
                })
                .collect(),
            state: model.zero(),
            model,
            bodies,
            contacts: vec![],
            compliance: Response::Rigid,
            pins: Default::default(),
            max_friction: false,
            impratio: 1.,
            euler: false,
        })
    }
    pub fn with_mounts(mut self, mut mounts: Vec<Mount>) -> Result<Self, &'static str> {
        if mounts.len() != self.bodies.len() {
            return Err("missing collider placement");
        }
        for i in 0..mounts.len() {
            let m = mounts[i];
            let b = &self.bodies[i];
            if m.owner > i
                || mounts[m.owner].owner != m.owner
                || (m.owner != i
                    && (b.mass != 0. || b.link.is_some() || self.bodies[m.owner].mass <= 0.))
                || (i == 0 && m.part != 0)
                || (i > 0 && !(mounts[i - 1].part..=mounts[i - 1].part + 1).contains(&m.part))
                || !m.offset.iter().all(|x| x.is_finite())
            {
                return Err("invalid compound placement");
            }
            normalize(&mut mounts[i].quat)?;
        }
        self.contacts.clear();
        self.mounts = mounts.into();
        Ok(self)
    }
    pub fn part(&self, collider: usize) -> usize {
        self.mounts[collider].part
    }
    pub fn clamp_target(&self, u: &mut [f64]) -> Result<(), &'static str> {
        if self.model.links.len() != u.len() || u.iter().any(|x| !x.is_finite()) {
            return Err("invalid target");
        }
        for (link, x) in self.model.links.iter().zip(u) {
            *x = x.clamp(link.control_limits()[0], link.control_limits()[1]);
        }
        Ok(())
    }
    pub fn drive_limits(&self) -> Vec<[f64; 2]> {
        self.model
            .links
            .iter()
            .map(|link| link.control_limits())
            .collect()
    }
    pub fn valid_target(&self, u: &[f64]) -> bool {
        self.model.links.len() == u.len()
            && self.model.links.iter().zip(u).all(|(link, x)| {
                x.is_finite() && link.control_limits()[0] <= *x && *x <= link.control_limits()[1]
            })
    }
    pub fn part_count(&self) -> usize {
        self.mounts.last().map_or(0, |m| m.part + 1)
    }
    pub(super) fn shapes(&self) -> SceneList<Shape> {
        let mut frames = vec![self.model.root(); self.model.links.len()];
        self.model.frames(&self.state, &mut frames);
        mounted_shapes(&self.bodies, &self.mounts, &frames)
    }
    /// Derive a read-only replay world without touching live state or its snapshots.
    pub fn replay(&self, q: &[f64]) -> Result<Self, &'static str> {
        let n = self.state.q.len();
        if n + 7 * self.bodies.iter().filter(|b| b.mass > 0.).count() != q.len()
            || !q.iter().all(|x| x.is_finite())
        {
            return Err("invalid replay coordinates");
        }
        let mut copy = self.clone();
        copy.state.q.copy_from_slice(&q[..n]);
        for (b, pose) in copy
            .bodies
            .iter_mut()
            .filter(|b| b.mass > 0.)
            .zip(q[n..].chunks_exact(7))
        {
            b.p.copy_from_slice(&pose[..3]);
            b.quat.copy_from_slice(&pose[3..]);
            normalize(&mut b.quat)?;
        }
        copy.contacts.clear();
        Ok(copy)
    }
    pub fn link_frames(&self) -> Vec<(V, R)> {
        let mut frames = vec![self.model.root(); self.model.links.len()];
        self.model.frames(&self.state, &mut frames);
        frames.into_iter().map(|f| (f.p, f.r)).collect()
    }
    /// Per-contact normal stiffness (N/m) and damping (N s/m).
    pub fn with_compliance(mut self, parameters: Option<[f64; 2]>) -> Result<Self, &'static str> {
        if let Some([k, d]) = parameters {
            if !k.is_finite()
                || k <= 0.
                || !d.is_finite()
                || d < 0.
                || !(1. / (self.model.dt * (d + self.model.dt * k))).is_finite()
            {
                return Err("invalid contact stiffness or damping");
            }
        }
        self.contacts.clear();
        self.compliance = parameters.map_or(Response::Rigid, Response::Spring);
        Ok(self)
    }
    pub fn with_relaxation(mut self, time: f64, ratio: f64) -> Result<Self, &'static str> {
        if !time.is_finite() || time < 2. * self.model.dt || !ratio.is_finite() || ratio < 0.5 {
            return Err("expected time_constant >= two timesteps and damping_ratio >= 0.5");
        }
        self.contacts.clear();
        self.compliance = Response::Relaxation(time, ratio);
        Ok(self)
    }
    pub fn with_pyramid(self, time: f64, ratio: f64) -> Result<Self, &'static str> {
        let mut world = self.with_relaxation(time, ratio)?;
        world.compliance = Response::Pyramid(time, ratio);
        Ok(world)
    }
    pub fn with_elliptic(self, time: f64, ratio: f64) -> Result<Self, &'static str> {
        let mut world = self.with_relaxation(time, ratio)?;
        world.compliance = Response::Elliptic(time, ratio);
        Ok(world)
    }
    /// Tight world-axis bounds of each authored part, merging its convex cells.
    pub fn part_bounds(&self) -> Vec<[V; 2]> {
        let mut bounds = vec![[[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]]; self.part_count()];
        for (shape, mount) in self.shapes().iter().zip(&self.mounts[..]) {
            let b = &mut bounds[mount.part];
            let mut include = |p: V| {
                for i in 0..3 {
                    b[0][i] = b[0][i].min(p[i]);
                    b[1][i] = b[1][i].max(p[i]);
                }
            };
            if let Some(h) = &shape.hull {
                for &p in &h.points {
                    include(add(shape.p, rotate(shape.r, p)));
                }
            } else {
                let (c, r) = shape.bounds();
                include(sub(c, r));
                include(add(c, r));
            }
        }
        bounds
    }
    pub fn initial_penetration(&self) -> f64 {
        let shapes = self.shapes();
        let mut depth = 0.0_f64;
        for (i, a) in self.mounts.iter().enumerate() {
            for (j, b) in self.mounts.iter().enumerate().skip(i + 1) {
                if a.owner == b.owner
                    || excluded(&self.mounts, &self.bodies, i, j)
                    || ignored(
                        &self.model.equations(),
                        &self.bodies[a.owner],
                        &self.bodies[b.owner],
                    )
                {
                    continue;
                }
                for (_, _, d) in hits(&shapes[i], &shapes[j]) {
                    depth = depth.max(d)
                }
            }
        }
        depth
    }
    pub fn with_euler_rotation(mut self, enabled: bool) -> Self {
        self.euler = enabled;
        self
    }
    pub fn bodies(&self) -> &[Body] {
        &self.bodies
    }
    pub fn advance(&mut self, u: &[f64], steps: usize) -> Result<(), &'static str> {
        self.advance_drive(u, None, steps)
    }
    /// Add per-coordinate efforts to the position servos before actuator saturation.
    pub fn advance_drive(
        &mut self,
        u: &[f64],
        effort: Option<&[f64]>,
        steps: usize,
    ) -> Result<(), &'static str> {
        self.advance_loaded(u, effort, &[], steps)
    }
    /// Hold loads for these steps only. Index by collider, on free owners only.
    pub fn advance_loaded(
        &mut self,
        u: &[f64],
        effort: Option<&[f64]>,
        loads: &[Wrench],
        steps: usize,
    ) -> Result<(), &'static str> {
        self.advance_measured(u, effort, loads, steps, |_| Ok(()))
    }

    /// Integrate once, preserving impulses from transients between camera frames.
    pub fn control_interval(
        &mut self,
        u: &[f64],
        effort: Option<&[f64]>,
        steps: usize,
    ) -> Result<Vec<PartInterval>, &'static str> {
        let mut parts = vec![PartInterval::default(); self.part_count()];
        let mut offset = 0;
        self.advance_measured(u, effort, &[], steps, |hits| {
            for c in hits {
                let normal = dot(c.normal, c.impulse).max(0.);
                for i in [c.a, c.b] {
                    parts[i].normal_impulse += normal;
                    if !parts[i].normal_impulse.is_finite() {
                        return Err("nonfinite normal impulse");
                    }
                }
                parts[c.a].add(offset, c.impulse, -1.)?;
                parts[c.b].add(offset, c.impulse, 1.)?;
            }
            offset += 1;
            Ok(())
        })?;
        Ok(parts)
    }

    fn advance_measured(
        &mut self,
        u: &[f64],
        effort: Option<&[f64]>,
        loads: &[Wrench],
        steps: usize,
        mut sample: impl FnMut(&[Contact]) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if !loads.is_empty()
            && (loads.len() != self.bodies.len()
                || loads.iter().zip(&self.bodies).any(|(w, b)| {
                    !w.iter().all(|x| x.is_finite()) || (b.mass == 0. && *w != [0.; 6])
                }))
        {
            return Err("invalid free-body wrench");
        }
        let mut bodies = self.bodies.clone();
        let mut contacts = self.contacts.clone();
        let mut proxies = Vec::new();
        let mut shapes = Vec::with_capacity(bodies.len());
        let mut constraints = Vec::new();
        let m = &self.model;
        let mut rk = if m.fluid.enabled()
            || matches!(m.integrator, Integrator::Rk4 | Integrator::Implicit)
            || matches!(
                self.compliance,
                Response::Elliptic(..) | Response::Pyramid(..)
            ) {
            vec![RkBody::default(); bodies.len()]
        } else {
            Vec::new()
        };
        m.integrate(
            &mut self.state,
            u,
            effort,
            steps,
            |eq, stage, q, v, f, l, b| {
                resolve(
                    eq,
                    q,
                    v,
                    u,
                    effort,
                    loads,
                    b,
                    f,
                    l,
                    &mut bodies,
                    &self.mounts,
                    self.compliance,
                    &self.pins,
                    self.max_friction,
                    self.impratio,
                    self.euler,
                    stage,
                    &mut rk,
                    &mut contacts,
                    &mut proxies,
                    &mut shapes,
                    &mut constraints,
                )?;
                if stage == 3 {
                    sample(&contacts)
                } else {
                    Ok(())
                }
            },
        )?;
        self.bodies = bodies;
        self.contacts = contacts;
        Ok(())
    }
}
fn excluded(mounts: &[Mount], bodies: &[Body], i: usize, j: usize) -> bool {
    let (x, y) = (&mounts[i], &mounts[j]);
    if x.exclusion_mask & y.exclusion_mask != 0
        || (x.contype & y.conaffinity == 0 && y.contype & x.conaffinity == 0)
    {
        return true;
    }
    [(i, j), (j, i)].iter().any(|&(a, b)| {
        mounts[a]
            .exclude_link
            .is_some_and(|k| bodies[b].link == Some(k))
    })
}
fn ignored(model: &Equations, x: &Body, y: &Body) -> bool {
    x.mass == 0.
        && y.mass == 0.
        && (x.link == y.link
            || x.link.zip(y.link).is_some_and(|(i, j)| {
                model.links[i].parent == Some(j) || model.links[j].parent == Some(i)
            }))
}

pub(crate) fn tangent_norm(a: f64, b: f64) -> f64 {
    // Keep the same evaluation order on both targets: the result now feeds
    // persistent impulses, so even small per-step differences accumulate.
    {
        let r = a.abs().max(b.abs());
        if r == 0. {
            0.
        } else {
            r * root64((a / r) * (a / r) + (b / r) * (b / r))
        }
    }
}
#[derive(Clone, Copy, Debug)]
enum Response {
    Rigid,
    Spring([f64; 2]),
    Relaxation(f64, f64),
    Pyramid(f64, f64),
    Elliptic(f64, f64),
}
include!("broadphase.rs");
include!("contact/rk.rs");
include!("mj_port.rs");
include!("pins.rs");
include!("pyramid.rs");
include!("elliptic.rs");
#[cfg(target_arch = "nvptx64")]
include!("local_contact.rs");
// The tangent update is a projected gradient step on a circular Coulomb
// cone. Use one scalar step for the whole tangent plane.
// Per-axis scaling before radial projection makes sliding depend on the
// arbitrary tangent basis. Include the articulated and free angular cross term.
fn tangent_step(a: &Row, b: &Row) -> f64 {
    let cross =
        a.j.iter()
            .zip(b.delta.iter())
            .map(|(j, d)| j * d)
            .sum::<f64>()
            + dot(a.arms[0], b.angular[0])
            + dot(a.arms[1], b.angular[1]);
    let hi = 0.5 * (a.den + b.den + tangent_norm(a.den - b.den, 2. * cross));
    let lo = (a.den + b.den - hi).max(0.);
    if hi <= 1e-12 {
        0.
    } else if lo <= 1e-12 * hi {
        // Avoid oscillation in a rank-deficient tangent plane.
        1. / hi
    } else {
        // Minimax Richardson step for a positive-definite block.
        2. / (hi + lo)
    }
}

fn project_tangent(c: &mut Constraint) {
    let length = tangent_norm(c.lambda[1], c.lambda[2]);
    let bound = c.mu * c.lambda[0];
    if length > bound {
        let scale = bound / length;
        c.lambda[1] *= scale;
        c.lambda[2] *= scale;
    }
}

// Reuse persistent rigid contacts only. Match in world space by authored
// part IDs, proximity and normal agreement. A prior point can seed at most
// one new constraint, even when convex cells share a part ID.
fn seed_contact(
    c: &mut Constraint,
    old: &mut [Contact],
    mounts: &[Mount],
    bodies: &[Body],
    v: &[f64],
    h: f64,
) {
    let a = mounts[c.hit.a];
    let b = mounts[c.hit.b];
    // Actuator targets can reverse without any change of pose.
    if bodies[a.owner].link.is_some() || bodies[b.owner].link.is_some() {
        return;
    }
    let speed = c.rows[0].speed(bodies, [a.owner, b.owner], v);
    if speed.abs() > 0.15 || c.bias > 0.1 {
        return;
    }
    let mut distance = (0.5 * h).min(0.002);
    distance *= distance;
    let mut best = None;
    for (k, hit) in old.iter().enumerate() {
        if hit.a != a.part || hit.b != b.part || dot(hit.normal, c.hit.normal) < 0.995 {
            continue;
        }
        let diff = sub(hit.point, c.hit.point);
        let r = dot(diff, diff);
        if r < distance {
            best = Some(k);
            distance = r;
        }
    }
    if let Some(k) = best {
        let hit = &mut old[k];
        // Bound the seeded velocity jump to reject impact impulses.
        let normal = dot(hit.impulse, c.hit.normal);
        if !normal.is_finite() || normal <= 0. || normal * c.rows[0].den > 0.5 {
            return;
        }
        for i in 0..3 {
            c.lambda[i] = dot(hit.impulse, c.rows[i].dir);
        }
        project_tangent(c);
        hit.normal = [0.; 3];
    }
}

// A collider attached to a free assembly uses its owner's node. Articulated
// links share one conservative node because joint reactions can travel
// through the mass solve. Static supports have no degrees of freedom and
// must never connect otherwise unrelated assemblies.
fn root_of(parents: &mut [u16; MAX_COLLIDERS], mut i: usize) -> usize {
    while parents[i] != 0 {
        let j = parents[i] as usize - 1;
        if parents[j] != 0 {
            parents[i] = parents[j];
        }
        i = j;
    }
    i
}
fn islands(rows: &mut [Constraint], mounts: &[Mount], bodies: &[Body]) -> [u64; WORDS] {
    let mut coupled = [0u64; WORDS];
    if rows.is_empty() {
        return coupled;
    }
    let mut parents = [0u16; MAX_COLLIDERS];
    let robot = bodies.iter().position(|b| b.link.is_some());
    let node = |k: usize| {
        let i = mounts[k].owner;
        if bodies[i].link.is_some() {
            robot
        } else if bodies[i].mass > 0. {
            Some(i)
        } else {
            None
        }
    };
    for c in rows.iter_mut() {
        let a = node(c.hit.a);
        let b = node(c.hit.b);
        // A zero-mobility normal was discarded during row construction.
        let i = a.or(b).unwrap_or(0);
        c.island = i;
        if let Some(j) = b {
            let u = root_of(&mut parents, i);
            let v = root_of(&mut parents, j);
            if u != v {
                parents[u.max(v)] = (u.min(v) + 1) as u16;
            }
        }
    }
    for c in rows.iter_mut() {
        let i = root_of(&mut parents, c.island);
        c.island = i;
        if bodies[mounts[c.hit.a].owner].mass > 0. && bodies[mounts[c.hit.b].owner].mass > 0. {
            coupled[i / 64] |= 1u64 << (i % 64);
        }
    }
    coupled
}
fn resolve(
    m: &Equations,
    q: &mut [f64],
    v: &mut [f64],
    ctrl: &[f64],
    effort: Option<&[f64]>,
    loads: &[Wrench],
    scratch: &mut [f64],
    f: &mut [Frame],
    l: &mut [f64],
    bodies: &mut [Body],
    mounts: &[Mount],
    compliance: Response,
    pins: &[Equality],
    max_friction: bool,
    impratio: f64,
    euler: bool,
    stage: usize,
    rk: &mut [RkBody],
    contacts: &mut SceneList<Contact, MAX_HITS>,
    proxies: &mut SceneList<Proxy>,
    shapes: &mut SceneList<Shape>,
    constraints: &mut SceneList<Constraint, MAX_HITS>,
) -> Result<(), &'static str> {
    let h = m.dt;
    let fourth = m.integrator == Integrator::Rk4;
    let full = m.integrator == Integrator::Implicit;
    let euler = euler || fourth || full;
    if !fourth {
        for (state, b) in rk.iter_mut().zip(bodies.iter()) {
            state.stage_w = b.w;
            state.stage_v = b.v;
        }
    }
    if fourth {
        contacts.clear();
        for (state, b) in rk.iter_mut().zip(bodies.iter()) {
            if b.mass > 0. {
                state.prepare(b, stage);
            }
        }
    }
    let pyramidal = matches!(compliance, Response::Pyramid(..));
    let elliptic = matches!(compliance, Response::Elliptic(..));
    let regularized = pyramidal || elliptic;
    // Capture endpoint velocities before any external force, gyro or warm start.
    let mut old_omega = [[[0.; 3]; 2]; MAX_PINS];
    for (i, e) in pins.iter().enumerate() {
        if e.soft.is_some() {
            for (side, id) in [Some(e.pin.a), e.pin.b].into_iter().enumerate() {
                if let Some(k) = id.filter(|&k| k >= q.len()) {
                    old_omega[i][side] = bodies[k - q.len()].w;
                }
            }
        }
    }
    for (i, b) in bodies.iter_mut().enumerate() {
        if b.mass > 0. {
            let (linear, angular) = b.acceleration(m.gravity, loads, i, m, None);
            b.v = add(b.v, mul(linear, h));
            if m.fluid.enabled() || !loads.is_empty() || euler {
                let accel = if euler {
                    add(angular, b.gyro())
                } else {
                    angular
                };
                b.w = add(b.w, mul(accel, h));
                if !b.v.iter().chain(&b.w).all(|x| x.is_finite()) {
                    return Err("nonfinite wrench response");
                }
            }
        }
    }
    let mut remaining = h;
    let mut impacts = 0;
    let mut predicted = None;
    for event in 0..=272 {
        let impact = event != 0;
        if impact && !q.is_empty() {
            m.factor(q, v, ctrl, effort, f, l, scratch)?;
        }
        // Acceleration constraints use the undamped mass matrix. Integrate
        // the resulting net joint impulse implicitly after the solve.
        let mut initial = [0.; STOP_CAPACITY];
        if full && !impact {
            for k in 0..v.len() {
                initial[k] = v[k] - h * scratch[k];
            }
        }
        let implicit = !fourth
            && !full
            && ((pins.is_empty() && regularized)
                || (!pins.is_empty() && pins.iter().all(|p| p.soft.is_some())))
            && !impact
            && !q.is_empty()
            && m.stops(q, true) == 0;
        if implicit {
            for k in 0..v.len() {
                v[k] -= h * scratch[k];
                initial[k] = v[k];
            }
            let raw = Equations {
                sections: m.sections,
                fluid: m.fluid,
                tendons: m.tendons,
                integrator: m.integrator,
                pattern: m.pattern,
                dt: 0.,
                links: m.links,
                gravity: m.gravity,
            };
            raw.factor(q, v, ctrl, effort, f, l, scratch)?;
            for k in 0..v.len() {
                v[k] += h * scratch[k];
            }
        }
        place(bodies, mounts, f, shapes);
        constraints.clear();
        broadphase(shapes, bodies, mounts, proxies);
        for a in 0..bodies.len() {
            for b in Candidates::new(proxies, a, bodies.len()) {
                let [i, j] = [mounts[a].owner, mounts[b].owner];
                let x = &bodies[i];
                let y = &bodies[j];
                if i == j || excluded(mounts, bodies, a, b) || ignored(m, x, y) {
                    continue;
                }
                for (point, n, depth) in hits(&shapes[a], &shapes[b]) {
                    // With zero inclusion margin, a touching pair belongs to
                    // the broad phase but has no active compliant rows yet.
                    if regularized && depth <= 0. {
                        continue;
                    }
                    let t = cross(n, if n[0].abs() < 0.8 { ID[0] } else { ID[1] });
                    let t = mul(t, 1. / root64(dot(t, t)));
                    let rows = [n, t, cross(n, t)].map(|d| Row::new(m, f, l, [x, y], point, d));
                    if rows[0].den < 1e-12 {
                        continue;
                    }
                    // Implicit Kelvin-Voigt normal response. Use the accumulated
                    // impulse in the residual so iterations do not harden the spring.
                    let mut pyramid = Pyramid::default();
                    let normal_only = mounts[a].normal_only && mounts[b].normal_only;
                    let friction = if normal_only {
                        0.
                    } else if regularized || max_friction {
                        bodies[a].friction.max(bodies[b].friction)
                    } else {
                        root64(bodies[a].friction * bodies[b].friction)
                    };
                    let (bias, softness) = match compliance {
                        Response::Spring([k, d]) => {
                            (depth * k / (d + h * k), 1. / (h * (d + h * k)))
                        }
                        Response::Pyramid(time, ratio) | Response::Elliptic(time, ratio) => {
                            // For box pairs use distance to the shared contact
                            // mid-plane. Reports still carry full geometric overlap.
                            let depth = if !shapes[a].sphere
                                && !shapes[b].sphere
                                && !shapes[a].complex()
                                && !shapes[b].complex()
                            {
                                0.5 * depth
                            } else {
                                depth
                            };
                            let impedance = impedance(depth);
                            let scale = 1. / (0.95 * time);
                            if !impact {
                                for k in 0..3 {
                                    let row = &rows[k];
                                    // Evaluate damping before the gyroscopic and external kicks.
                                    let mut pre = row
                                        .j
                                        .iter()
                                        .zip(v.iter().zip(scratch.iter()))
                                        .map(|(j, (vel, a))| j * (vel - h * a))
                                        .sum::<f64>();
                                    for (side, id) in [i, j].into_iter().enumerate() {
                                        if bodies[id].mass > 0. {
                                            let sign = if side == 0 { -1. } else { 1. };
                                            pre += dot(row.arms[side], rk[id].stage_w)
                                                + sign * dot(row.dir, rk[id].stage_v);
                                        }
                                    }
                                    pyramid.target[k] = (1. - 2. * h * scale) * pre;
                                }
                                pyramid.target[0] +=
                                    h * (scale / ratio) * (scale / ratio) * impedance * depth;
                            }
                            let mass = inverse_weight(m, f, l, x) + inverse_weight(m, f, l, y);

                            if elliptic || normal_only {
                                // Four identical normal edges share the impulse under
                                // a frictionless pyramidal contact. Each needs 4R.
                                let r = ((1. - impedance) * mass / impedance).max(1e-15);
                                (0., if elliptic { r } else { 4. * r })
                            } else {
                                (0., pyramid_r(friction, mass, impedance, impratio))
                            }
                        }
                        Response::Relaxation(time, ratio) => {
                            // Normal acceleration target. Undo the free bodies' external kick;
                            // driven joint velocities are evaluated after the servo update.
                            let external =
                                rows[0].free_acceleration(bodies, [i, j], m.gravity, loads, m, rk);
                            let speed = rows[0].speed(bodies, [i, j], v) - h * external;
                            // Smooth impedance ramp over the first millimetre.
                            let impedance = impedance(depth);
                            let scale = 1. / (0.95 * time);
                            let omega = scale / ratio;
                            let target = speed
                                + h * (omega * omega * impedance * depth - 2. * scale * speed);
                            // Approximate four pyramid edges by one regularized normal.
                            let mu = bodies[a].friction.max(bodies[b].friction);
                            let weight = 0.5 * mu * mu * (1. + mu * mu);
                            (target, rows[0].den * weight * (1. - impedance) / impedance)
                        }
                        Response::Rigid => ((0.18 * (depth - 1e-5).max(0.) / h).min(1.), 0.),
                    };
                    #[cfg(target_arch = "nvptx64")]
                    if constraints.len() == MAX_HITS {
                        return Err("contact capacity");
                    }
                    constraints.push(Constraint {
                        island: 0,
                        tangent_step: tangent_step(&rows[1], &rows[2]),
                        rows,
                        mu: friction,
                        pyramid,
                        lambda: [0.; 3],
                        bias: if impact { 0. } else { bias },
                        softness,
                        hit: Contact {
                            a,
                            b,
                            point,
                            normal: n,
                            depth,
                            impulse: [0.; 3],
                        },
                    });
                }
            }
        }
        // Only the outer tick owns a soft force. CCD substeps can add
        // rigid impact impulses but must not integrate a spring twice.
        let mut blocks = [Block::EMPTY; MAX_PINS];
        let mut count = 0;
        for (idx, pin) in pins.iter().enumerate() {
            if impact && pin.soft.is_some() {
                continue;
            }
            let block = &mut blocks[count];
            count += 1;
            block.prepare(pin, m, q, f, l, bodies)?;
            if let Some(s) = pin.soft {
                let error = residual(pin, m, q, f, bodies);
                let mut square = dot(error, error);
                let partner = match pin.law {
                    Law::Point => pins
                        .get(idx + 1)
                        .filter(|p| matches!(p.law, Law::Rotation(..))),
                    Law::Rotation(..) => idx
                        .checked_sub(1)
                        .and_then(|k| pins.get(k))
                        .filter(|p| matches!(p.law, Law::Point)),
                    _ => None,
                };
                if let Some(other) =
                    partner.filter(|e| e.pin.a == pin.pin.a && e.pin.b == pin.pin.b)
                {
                    let r = residual(other, m, q, f, bodies);
                    square += dot(r, r);
                }
                let (stiff, damp, reg) = s.coefficients(root64(square), h);
                block.regularizer = reg;
                for row in 0..3 {
                    let mut speed = 0.;
                    for k in 0..v.len() {
                        speed += block.jac[row][k] * (v[k] - h * scratch[k]);
                    }
                    for (side_index, side) in block.rigid.iter().enumerate() {
                        if let Some(id) = side.body {
                            let body = &bodies[id];
                            let (a, _) = body.acceleration(m.gravity, loads, id, m, rk.get(id));
                            speed += dot(side.linear[row], sub(body.v, mul(a, h)))
                                + dot(side.angular[row], old_omega[idx][side_index]);
                        }
                    }
                    block.bias[row] = (h * damp - 1.) * speed + h * stiff * error[row];
                    block.matrix[4 * row] += reg;
                }
            }
        }
        let blocks = &blocks[..count];
        let mut schur = Schur([0.; DIM * DIM]);
        schur.factor(blocks, q.len())?;
        let mut accumulated = [0.; DIM];
        if !impact && !contacts.is_empty() && matches!(compliance, Response::Rigid) {
            for c in constraints.iter_mut() {
                seed_contact(c, contacts, mounts, bodies, v, h);
            }
            for c in constraints.iter() {
                if c.lambda[0] == 0. {
                    continue;
                }
                let pair = [mounts[c.hit.a].owner, mounts[c.hit.b].owner];
                for i in 0..3 {
                    c.rows[i].apply(bodies, pair, v, c.lambda[i]);
                }
            }
        }
        let stops = m.stops(q, !impact);
        let goals = m.stop_goals(q, v, scratch, stops);
        let mut stop_impulses = [0.; STOP_CAPACITY];
        let extended = islands(constraints, mounts, bodies);
        let mut active = [u64::MAX; WORDS];
        if pyramidal {
            prepare_edges(constraints);
        } else if elliptic {
            prepare_ellipses(constraints, impratio);
        }
        let rounds = if elliptic {
            1024
        } else if stops != 0 || !pins.is_empty() {
            256
        } else if regularized {
            192
        } else {
            96
        };
        #[cfg(target_arch = "nvptx64")]
        let rounds = if pins.is_empty()
            && pyramidal
            && stops == 0
            && cached_sweeps(constraints, mounts, bodies, v, rounds)
        {
            0
        } else {
            rounds
        };
        // Begin on the equality solution before applying cone impulses.
        let joint_cone = regularized && !blocks.is_empty() && !constraints.is_empty();
        if joint_cone {
            schur.project(blocks, v, bodies, &mut accumulated)?;
        }
        let mut age = 0;
        for sweep in 0..rounds {
            let momentum = if sweep + 1 == rounds {
                0.
            } else {
                age as f64 / (age + 3) as f64
            };
            age += 1;
            let mut correlation = 0.;
            let mut next = [0u64; WORDS];
            for c in constraints.iter_mut() {
                let word = c.island / 64;
                let bit = 1u64 << (c.island % 64);
                if active[word] & bit == 0 {
                    continue;
                }
                let mut change = 0f64;
                let previous = c.lambda;
                let pair = [mounts[c.hit.a].owner, mounts[c.hit.b].owner];
                if regularized {
                    let before = c.pyramid;
                    let residual = if elliptic {
                        solve_ellipse(c, bodies, pair, v, impratio, momentum)
                    } else {
                        solve_edges(c, bodies, pair, v, momentum)
                    };
                    if residual > if elliptic { 1e-15 } else { 1e-12 } {
                        next[word] |= bit;
                    }
                    if joint_cone || elliptic {
                        for e in 0..4 {
                            let x = c.pyramid.previous[e];
                            correlation += (before.edges[e] - x) * (x - before.previous[e]);
                        }
                    }
                    continue;
                }
                let r = &c.rows[0];
                let old = c.lambda[0];
                c.lambda[0] = (old
                    + (c.bias - r.speed(bodies, pair, v) - c.softness * old)
                        / (r.den + c.softness))
                    .max(0.);
                r.apply(bodies, pair, v, c.lambda[0] - old);
                let old = c.lambda;
                for i in 1..3 {
                    let r = &c.rows[i];
                    c.lambda[i] -= r.speed(bodies, pair, v) * c.tangent_step;
                }
                project_tangent(c);
                for i in 1..3 {
                    c.rows[i].apply(bodies, pair, v, c.lambda[i] - old[i])
                }
                for i in 0..3 {
                    change = change.max((c.lambda[i] - previous[i]).abs())
                }
                if change >= 1e-12 && (sweep < 23 || extended[word] & bit != 0) {
                    next[word] |= bit;
                }
            }
            if regularized {
                for c in constraints.iter_mut() {
                    if active[c.island / 64] & (1u64 << (c.island % 64)) == 0 {
                        continue;
                    }
                    let pair = [mounts[c.hit.a].owner, mounts[c.hit.b].owner];
                    for k in 0..3 {
                        c.rows[k].apply(bodies, pair, v, c.pyramid.delta[k]);
                    }
                }
            }
            // A positive gradient/displacement product signals overshoot.
            if correlation > 0. {
                age = 0;
            }
            let mut projected = if pins.is_empty() {
                0.
            } else {
                schur.project(blocks, v, bodies, &mut accumulated)?
            };
            if stops != 0 {
                projected = projected.max(m.project_stops(
                    q,
                    v,
                    l,
                    scratch,
                    stops,
                    &mut stop_impulses,
                    &goals,
                )?);
            }
            if projected > 1e-12 {
                // Re-apply the regularized block even without contacts: a one-pass
                // residual can accumulate into incompatible coincident limit rows.
                // Bilateral constraints can bridge separate contact islands.
                for c in constraints.iter() {
                    if !pins.is_empty()
                        || bodies[mounts[c.hit.a].owner].link.is_some()
                        || bodies[mounts[c.hit.b].owner].link.is_some()
                    {
                        next[c.island / 64] |= 1u64 << (c.island % 64);
                    }
                }
                if sweep + 1 == rounds {
                    return Err("contact, pin and joint stops did not converge");
                }
                active = next;
                continue;
            }
            if next.iter().all(|&mask| mask == 0) {
                break;
            }
            active = next;
        }
        if stops != 0 {
            m.enforce_stops(q, v, l, scratch, false)?;
        }
        if full && !impact {
            m.implicit_kick(q, &initial[..v.len()], v, ctrl, effort, f, l, scratch)?;
        }
        if !impact && (full || (m.fluid.enabled() && m.integrator == Integrator::ImplicitFast)) {
            for (i, (b, state)) in bodies.iter_mut().zip(rk.iter()).enumerate() {
                if b.mass > 0. {
                    b.implicit_spin(state, h, m, i, full)?;
                }
            }
        }
        if implicit {
            // (M+hD)^-1 M dv = dv - (M+hD)^-1 hD dv.
            m.factor(q, &initial[..v.len()], ctrl, effort, f, l, scratch)?;
            let mut rhs = vec![0.; v.len()];
            for (k, link) in m.links.iter().enumerate() {
                let master = link.coupled.unwrap_or(k);
                let drive =
                    link.drive(ctrl[master], q[k], initial[k]) + effort.map_or(0., |u| u[k]);
                let d = link.implicit_damping(drive, m.integrator);
                rhs[master] += h * d * (v[master] - initial[master]);
            }
            if m.integrator == Integrator::ImplicitFast {
                m.drag_rows(&initial[..v.len()], f, |last, j, _, damping| {
                    let mut dv = 0.;
                    for k in 0..=last {
                        let master = m.links[k].coupled.unwrap_or(k);
                        dv += j[k] * (v[master] - initial[master]);
                    }
                    for k in 0..=last {
                        rhs[m.links[k].coupled.unwrap_or(k)] += h * damping * j[k] * dv;
                    }
                });
                for row in Cables(m.tendons) {
                    let x = CableEval::measure(row, q, &initial[..q.len()], m.links, f);
                    let (_, damping) = x.load(row, ctrl);
                    for i in 0..q.len() {
                        let mut delta = 0.;
                        for j in 0..q.len() {
                            if !m.pattern.has(i, j) {
                                continue;
                            }
                            let k = m.links[j].coupled.unwrap_or(j);
                            delta += x.j[j] * (v[k] - initial[k]);
                        }
                        rhs[m.links[i].coupled.unwrap_or(i)] += h * damping * x.j[i] * delta;
                    }
                }
            }
            let correction = backsolve(m, l, rhs);
            for k in 0..v.len() {
                v[k] -= correction[k];
            }
            m.sync_followers(q, v);
        }
        if !impact {
            contacts.clear();
        }
        // A linear cast may need multiple refinements when a body rotates.
        // Only charge the impact budget once the solve actually transfers
        // normal impulse. Every prediction still counts toward the bounded
        // subdivision loop, including misses and grazing contacts.
        if let Some((a, b)) = predicted {
            if constraints.iter().any(|c| {
                c.lambda[0] > 1e-12
                    && ((c.hit.a, c.hit.b) == (a, b) || (c.hit.b, c.hit.a) == (a, b))
            }) {
                predicted = None;
                impacts += 1;
                if impacts > 16 {
                    return Err("too many impacts within one tick");
                }
            }
        }
        for c in constraints.iter_mut() {
            if impact && c.lambda[0] <= 1e-12 {
                continue;
            }
            #[cfg(target_arch = "nvptx64")]
            if contacts.len() == MAX_HITS {
                return Err("impact capacity");
            }
            for i in 0..3 {
                c.hit.impulse = add(c.hit.impulse, mul(c.rows[i].dir, c.lambda[i]))
            }
            c.hit.a = mounts[c.hit.a].part;
            c.hit.b = mounts[c.hit.b].part;
            contacts.push(c.hit.clone())
        }

        if fourth {
            for (state, b) in rk.iter_mut().zip(bodies.iter_mut()) {
                if b.mass > 0. {
                    state.finish(b, stage, h)?;
                }
            }
            m.sync_followers(q, v);
            return Ok(());
        }
        if remaining <= 0. {
            // Exact end-of-tick stops must still exchange reactions with supports.
            m.sync_followers(q, v);
            return Ok(());
        }
        let stop = m.stop_time(q, v, remaining);
        let drift = stop.unwrap_or(remaining);
        let rigid = matches!(compliance, Response::Rigid);
        let (window, fast) = if rigid {
            drift_window(m, f, v, shapes, bodies, mounts, drift)
        } else {
            (drift, false)
        };
        let time = if fast {
            first_impact(euler, m, f, v, shapes, bodies, mounts, window, predicted)
        } else {
            None
        };
        predicted = time.map(|(_, a, b)| (a, b));
        let advance = time.map_or(window, |(t, _, _)| t);
        if advance <= 0. || !advance.is_finite() {
            return Err("invalid collision interval");
        }
        m.travel(q, v, advance)?;
        for b in bodies.iter_mut() {
            if b.mass > 0. {
                b.drift(advance, euler)?
            }
        }
        remaining -= advance;
        if remaining <= 0. && stop.is_none() {
            return Ok(());
        }
    }
    Err("too many motion subdivisions")
}

// Post-impulse velocity of the shape center and a bound on the
// motion due to changing orientation along its kinematic chain.
fn motion(m: &Equations, f: &[Frame], v: &[f64], b: &Body, s: &Shape) -> (V, f64) {
    let (velocity, turn, _) = motion_until(m, f, v, b, s, None);
    (velocity, turn)
}
fn motion_until(
    m: &Equations,
    f: &[Frame],
    v: &[f64],
    b: &Body,
    s: &Shape,
    stop: Option<usize>,
) -> (V, f64, V) {
    let mut linear = b.v;
    let radius = if s.sphere {
        0.
    } else {
        root64(dot(s.half, s.half))
    };
    let mut velocity = b.v;
    let mut turn = 0.;
    if b.mass > 0. && b.w != [0.; 3] {
        let arm = sub(s.p, b.center());
        let spin = cross(b.w, arm);
        velocity = add(velocity, spin);
        turn = root64(dot(spin, spin)) + radius * root64(dot(b.w, b.w));
    }
    let mut link = b.link;
    while let Some(k) = link {
        if Some(k) == stop {
            break;
        }
        let joint = &m.links[k];
        let speed = v[joint.coupled.unwrap_or(k)];
        let axis = mul(f[k].axis, speed);
        if joint.slide {
            velocity = add(velocity, axis);
            linear = add(linear, axis);
        } else {
            let spin = cross(axis, sub(s.p, f[k].p));
            velocity = add(velocity, spin);
            turn += root64(dot(spin, spin)) + radius * speed.abs();
        }
        link = joint.parent;
    }
    (velocity, turn, linear)
}

// A rigid transform shared by both colliders cannot change their separation.
// Links are topologically ordered. Strip the common prefix before bounding
// relative translation and the total chord length of all remaining hinges.
fn common_link(m: &Equations, mut a: Option<usize>, mut b: Option<usize>) -> Option<usize> {
    while let (Some(x), Some(y)) = (a, b) {
        if x == y {
            return Some(x);
        }
        if x > y {
            a = m.links[x].parent;
        } else {
            b = m.links[y].parent;
        }
    }
    None
}

// A linear cast handles translating primitives. Bound the distance between
// actual pose evaluations for rotating shapes. A change
// of direction at a joint limit must invalidate extrapolation beyond it.
fn drift_window(
    m: &Equations,
    f: &[Frame],
    v: &[f64],
    shapes: &[Shape],
    bodies: &[Body],
    mounts: &[Mount],
    h: f64,
) -> (f64, bool) {
    let mut window = h;
    let mut fast = false;
    for (i, a) in shapes.iter().enumerate() {
        let b = &bodies[mounts[i].owner];
        if b.mass == 0. && b.link.is_none() {
            continue;
        }
        let (u, turn) = motion(m, f, v, b, a);
        let r = extent(a);
        let speed = root64(dot(u, u));
        fast |= speed * m.dt >= 0.5 * r;
        if turn * h < 0.5 * r {
            continue;
        }
        let (pa, ra) = a.bounds();
        for (j, other) in shapes.iter().enumerate() {
            let y = &bodies[mounts[j].owner];
            if mounts[i].owner == mounts[j].owner
                || ignored(m, b, y)
                || excluded(mounts, bodies, i, j)
            {
                continue;
            }
            let common = common_link(m, b.link, y.link);
            let (_, arc, va) = motion_until(m, f, v, b, a, common);
            if arc * h < 0.5 * r {
                continue;
            }
            let (_, other_arc, vb) = motion_until(m, f, v, y, other, common);
            let (pb, rb) = other.bounds();
            let delta = mul(sub(va, vb), h);
            let margin = (arc + other_arc) * h + 1e-10;
            if (0..3).all(|k| {
                (pb[k] - pa[k] - 0.5 * delta[k]).abs()
                    <= ra[k] + rb[k] + 0.5 * delta[k].abs() + margin
            }) {
                window = window.min(0.125 * r / arc);
            }
        }
    }
    (window, fast)
}
fn extent(a: &Shape) -> f64 {
    if a.sphere {
        a.half[0]
    } else {
        a.half[0].min(a.half[1]).min(a.half[2])
    }
}

// Probe the same drift used by integrate, without consuming momentum or
// modifying solver caches. Prismatic chains translate exactly here. Rotating
// articulated chains retain the ordinary cast and angular drift limit.
fn drift_probe(
    euler: bool,
    root: &Body,
    mount: &Mount,
    shape: &Shape,
    velocity: V,
    t: f64,
) -> Option<Shape> {
    let mut probe = shape.clone();
    if root.mass > 0. {
        let mut next = root.clone();
        next.drift(t, euler).ok()?;
        let r = basis(next.quat);
        probe.p = add(next.p, rotate(r, mount.offset));
        probe.r = basis(mount.quat).map(|e| rotate(r, e));
    } else {
        probe.p = add(probe.p, mul(velocity, t));
    }
    Some(probe)
}

fn first_impact(
    euler: bool,
    m: &Equations,
    f: &[Frame],
    v: &[f64],
    shapes: &[Shape],
    bodies: &[Body],
    mounts: &[Mount],
    h: f64,
    retry: Option<(usize, usize)>,
) -> Option<(f64, usize, usize)> {
    let mut first = None;
    let mut end = h;
    for (i, a) in shapes.iter().enumerate() {
        let x = &bodies[mounts[i].owner];
        if x.mass == 0. && x.link.is_none() {
            continue;
        }
        let (velocity, _) = motion(m, f, v, x, a);
        let r = extent(a);
        // Eligibility uses the full tick, even when a curved path has
        // shortened this trial interval. Recast from each updated pose.
        if dot(velocity, velocity) * m.dt * m.dt < r * r * 0.25 {
            continue;
        }
        let (p, ra) = a.bounds();
        for (j, b) in shapes.iter().enumerate() {
            if mounts[i].owner == mounts[j].owner {
                continue;
            }
            let y = &bodies[mounts[j].owner];
            if ignored(m, x, y) || excluded(mounts, bodies, i, j) {
                continue;
            }
            let relative = sub(velocity, motion(m, f, v, y, b).0);
            let u = mul(relative, h);
            let length2 = dot(u, u);
            if length2 == 0. || dot(relative, relative) * m.dt * m.dt < r * r * 0.25 {
                continue;
            }
            let (q, rb) = b.bounds();
            if (0..3).any(|k| (q[k] - p[k] - 0.5 * u[k]).abs() > ra[k] + rb[k] + 0.5 * u[k].abs()) {
                continue;
            }
            let entry = if a.complex() || b.complex() {
                super::convex::cast(a, b, u)
            } else {
                super::collision::cast(a, b, u)
            };
            if let Some(t) = entry {
                // Move a sub-nanometre inside to let the regular narrow phase
                // build the full contact patch, even at a face/face impact.
                let mut dt = h * (t + 1e-10 / root64(length2));
                if retry == Some((i, j)) || retry == Some((j, i)) {
                    // A grazing, rotating face can move away nearly as fast
                    // as translation closes the gap. Bracket on actual poses
                    // within 1/64 of the thinner feature, then bisect. An
                    // empty bracket advances only this bounded probe. Other
                    // pairs and joint stops can still shorten the step.
                    let (_, wx) = motion(m, f, v, x, a);
                    let (vy, wy) = motion(m, f, v, y, b);
                    let speed = root64(dot(relative, relative)) + 2. * (wx + wy);
                    let span = (r.min(extent(b)) / (64. * speed)).min(h);
                    if dt < span
                        && (wx + wy) > 0.
                        && (x.link.is_none() || wx == 0.)
                        && (y.link.is_none() || wy == 0.)
                    {
                        let overlap = |at| -> Option<bool> {
                            let pa = drift_probe(euler, x, &mounts[i], a, velocity, at)?;
                            let pb = drift_probe(euler, y, &mounts[j], b, vy, at)?;
                            Some(!hits(&pa, &pb).is_empty())
                        };
                        match overlap(span) {
                            Some(false) => dt = span,
                            Some(true) => {
                                let (mut lo, mut hi) = (0., span);
                                for _ in 0..28 {
                                    let mid = (lo + hi) * 0.5;
                                    match overlap(mid) {
                                        Some(true) => hi = mid,
                                        Some(false) => lo = mid,
                                        None => break,
                                    }
                                }
                                dt = hi;
                            }
                            None => {}
                        }
                    }
                }
                if dt > 0. && dt < end {
                    end = dt;
                    first = Some((dt, i, j));
                }
            }
        }
    }
    first
}
include!("contact_device.rs");
include!("tactile_device.rs");

#[cfg(test)]
mod rotation_tests {
    use super::*;

    #[test]
    fn interval_counts_distinct_steps_and_sums_manifold_points() {
        let mut part = PartInterval::default();
        part.add(3, [1., 2., 3.], 1.).unwrap();
        part.add(3, [1., 1., 0.], -1.).unwrap();
        part.add(8, [0., -1., 0.], 1.).unwrap();
        assert_eq!(part.first, Some(3));
        assert_eq!(part.active_steps, 2);
        assert_eq!(part.impulse, [0., 0., 3.]);
    }

    fn eccentric() -> Body {
        Body {
            link: None,
            sphere: false,
            hull: None,
            inertial: Some((
                [0.08, -0.02, 0.03],
                [[0.04, 0.005, 0.], [0.005, 0.06, 0.008], [0., 0.008, 0.08]],
            )),
            half: [0.2, 0.15, 0.1],
            mass: 2.,
            friction: 0.4,
            p: [0.; 3],
            quat: [0.5, 0.5, -0.5, 0.5],
            v: [0.3, -0.1, 1.],
            w: [8., 13., -6.],
        }
    }

    fn conserved(b: &Body) -> (f64, V) {
        let r = basis(b.quat);
        let w = r.map(|axis| dot(b.w, axis));
        let p = rotate(r, rotate(b.inertial.unwrap().1, w));
        (dot(b.w, p) * 0.5, p)
    }

    #[test]
    fn torque_free_drift_and_reversal() {
        let initial = eccentric();
        let (e0, p0) = conserved(&initial);
        let mut b = initial.clone();
        for _ in 0..5000 {
            b.integrate(0.002).unwrap();
        }
        let (e, p) = conserved(&b);
        assert!((e / e0 - 1.).abs() < 1e-10);
        assert!(dot(sub(p, p0), sub(p, p0)) < 1e-20);
        let error = sub(b.center(), add(initial.center(), mul(b.v, 10.)));
        assert!(dot(error, error) < 1e-20);
        b.w = mul(b.w, -1.);
        b.v = mul(b.v, -1.);
        for _ in 0..5000 {
            b.integrate(0.002).unwrap();
        }
        for i in 0..4 {
            assert!((b.quat[i] - initial.quat[i]).abs() < 1e-8);
        }
        for i in 0..3 {
            assert!((b.p[i] - initial.p[i]).abs() < 1e-8);
            assert!((b.w[i] + initial.w[i]).abs() < 1e-8);
        }
    }

    #[test]
    fn fast_substeps_do_not_repeat_translation_or_gravity() {
        let mut b = eccentric();
        b.w = [410., -15., 310.];
        let c = b.center();
        let e = conserved(&b).0;
        let mut sim =
            World::new(Model::new(vec![], 0.002, [0., 0., -9.81]).unwrap(), vec![b]).unwrap();
        sim.advance(&[], 1).unwrap();
        let end = &sim.bodies()[0];
        let error = sub(
            end.center(),
            add(c, mul([0.3, -0.1, 1. - 9.81 * 0.002], 0.002)),
        );
        assert!(dot(error, error) < 1e-24);
        assert!((conserved(end).0 / e - 1.).abs() < 1e-11);
    }

    #[test]
    fn rotation_budget_failure_is_transactional() {
        let mut b = eccentric();
        b.w = [1e6, 0., 0.];
        let mut sim = World::new(
            Model::new(vec![], 0.002, [0., 0., -9.81]).unwrap(),
            vec![b.clone()],
        )
        .unwrap();
        assert!(sim.advance(&[], 1).is_err());
        let end = &sim.bodies()[0];
        assert_eq!(b.p, end.p);
        assert_eq!(b.v, end.v);
        assert_eq!(b.w, end.w);
        assert_eq!(b.quat, end.quat);
    }
}
