//! Position-driven manipulation. No access to object poses or simulator state.
use super::*;

/// Recover one isolated footprint on a calibrated horizontal support.
/// The depth buffer contains optical Z, with zero for missing rays.
pub fn locate(
    depth: &[f32],
    size: [usize; 2],
    intrinsics: [f64; 4],
    origin: V,
    axes: R,
    bounds: [V; 2],
) -> Result<(V, V, usize), &'static str> {
    let [width, height] = size;
    let [fx, fy, cx, cy] = intrinsics;
    let [lo, hi] = bounds;
    if width == 0
        || height == 0
        || width.checked_mul(height) != Some(depth.len())
        || fx <= 0.
        || fy <= 0.
        || !origin
            .iter()
            .chain(&intrinsics)
            .chain(axes.iter().flatten())
            .chain(&lo)
            .chain(&hi)
            .all(|x| x.is_finite())
        || (0..3).any(|i| lo[i] >= hi[i] || (dot(axes[i], axes[i]) - 1.).abs() > 1e-7)
        || (dot(cross(axes[0], axes[1]), axes[2]) - 1.).abs() > 1e-10
    {
        return Err("invalid depth calibration");
    }
    let mut points = vec![];
    for (i, &z) in depth.iter().enumerate() {
        if !z.is_finite() || z <= 0. {
            continue;
        }
        let ray = [
            ((i % width) as f64 - cx) / fx,
            ((i / width) as f64 - cy) / fy,
            1.,
        ];
        let p = add(origin, mul(rotate(axes, ray), z as f64));
        if (0..3).all(|k| p[k] > lo[k] && p[k] < hi[k]) && p[2] > lo[2] + 0.004 {
            points.push(p)
        }
    }
    if points.len() < 16 {
        return Err("insufficient tabletop depth");
    }
    // Percentiles reject isolated depth spikes. Include the inferred support height.
    let mut a = lo;
    let mut b = hi;
    let n = points.len();
    for k in 0..3 {
        let mut values: Vec<_> = points.iter().map(|p| p[k]).collect();
        let rank = n / 100;
        if k < 2 {
            a[k] = *values.select_nth_unstable_by(rank, f64::total_cmp).1;
        }
        b[k] = *values
            .select_nth_unstable_by(n - 1 - rank, f64::total_cmp)
            .1;
    }
    if (0..2).any(|k| b[k] - a[k] < 0.003) {
        return Err("degenerate target footprint");
    }
    Ok((mul(add(a, b), 0.5), sub(b, a), n))
}

impl Model {
    /// Damped least squares on the six-dimensional tool residual.
    /// Orientation is kept at the starting tool frame throughout the pick.
    pub fn solve_tool(
        &self,
        seed: &[f64],
        link: usize,
        tip: V,
        goal: V,
        axes: R,
    ) -> Result<Vec<f64>, &'static str> {
        let n = self.links.len();
        if !goal
            .iter()
            .chain(axes.iter().flatten())
            .all(|x| x.is_finite())
            || axes.iter().any(|&v| (dot(v, v) - 1.).abs() > 1e-7)
            || (dot(cross(axes[0], axes[1]), axes[2]) - 1.).abs() > 1e-10
        {
            return Err("invalid target pose");
        }
        let mut state = State {
            q: seed.to_vec(),
            v: vec![0.; n],
            tick: 0,
        };
        for _ in 0..40 {
            let (p, r, j, _) = self.evaluate(&state, &state.v, link, tip)?;
            let d = sub(goal, p);
            let mut w = [0.; 3];
            let mut trace = 0.;
            for i in 0..3 {
                w = add(w, mul(cross(r[i], axes[i]), 0.5));
                trace += dot(r[i], axes[i]);
            }
            if dot(d, d) < 1e-10 && trace > 3. - 1e-8 {
                return Ok(state.q);
            }
            if trace < -0.999999 {
                return Err("antipodal tool orientation");
            }
            let mut rhs = [d[0], d[1], d[2], w[0], w[1], w[2]];
            let mut h = [0.; 36];
            for i in 0..6 {
                h[6 * i + i] = 0.0001;
                for k in 0..=i {
                    h[6 * i + k] += j.iter().map(|col| col[i] * col[k]).sum::<f64>();
                }
            }
            solve(&mut h, &mut rhs, 6)?;
            for (i, col) in j.iter().enumerate() {
                let dq = col.iter().zip(rhs).map(|(x, y)| x * y).sum::<f64>();
                let l = &self.links[i];
                state.q[i] = (state.q[i] + dq.clamp(-0.12, 0.12)).clamp(l.limits[0], l.limits[1]);
            }
        }
        Err("unreachable tool pose")
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Stage {
    Approach,
    Descend,
    Close,
    Lift,
    Hold,
    Done,
    Lost,
    Miss,
}
impl Stage {
    fn label(self) -> &'static str {
        match self {
            Self::Approach => "approach",
            Self::Descend => "descend",
            Self::Close => "close",
            Self::Lift => "lift",
            Self::Hold => "hold",
            Self::Done => "done",
            Self::Lost => "lost",
            Self::Miss => "miss",
        }
    }
}
pub struct Pick {
    model: Model,
    link: usize,
    tip: V,
    axes: R,
    fingers: [usize; 2],
    start: V,
    goal: V,
    clearance: f64,
    height: f64,
    phase: Stage,
    time: f64,
    period: f64,
    stable: f64,
    loss: f64,
}
impl Pick {
    pub fn new(
        model: Model,
        q: Vec<f64>,
        link: usize,
        tip: V,
        fingers: [usize; 2],
        goal: V,
        clearance: f64,
        height: f64,
        period: f64,
    ) -> Result<Self, &'static str> {
        let n = model.links.len();
        if fingers[0] == fingers[1]
            || fingers.iter().any(|&i| i >= n || !model.links[i].slide)
            || !goal.iter().all(|x| x.is_finite())
            || !(0.01..=0.4).contains(&clearance)
            || !(0.01..=0.4).contains(&height)
            || !(0.001..=0.05).contains(&period)
        {
            return Err("invalid pick specification");
        }
        let state = State {
            q,
            v: vec![0.; n],
            tick: 0,
        };
        let (start, axes, j, _) = model.evaluate(&state, &state.v, link, tip)?;
        if fingers.iter().any(|&i| j[i] != [0.; 6]) {
            return Err("tool must precede fingers");
        }
        let pre = model.solve_tool(&state.q, link, tip, add(goal, [0., 0., clearance]), axes)?;
        let closed = model.solve_tool(&pre, link, tip, goal, axes)?;
        model.solve_tool(&closed, link, tip, add(goal, [0., 0., height]), axes)?;
        Ok(Self {
            model,
            link,
            tip,
            axes,
            fingers,
            start,
            goal,
            clearance,
            height,
            phase: Stage::Approach,
            time: 0.,
            period,
            stable: 0.,
            loss: 0.,
        })
    }
    pub fn stage(&self) -> &'static str {
        self.phase.label()
    }
    pub fn command(
        &mut self,
        q: Vec<f64>,
        forces: [f64; 2],
    ) -> Result<Option<(Vec<f64>, V)>, &'static str> {
        if !forces.iter().all(|x| x.is_finite() && *x >= 0.) {
            return Err("invalid pad forces");
        }
        let state = State {
            q,
            v: vec![0.; self.model.links.len()],
            tick: 0,
        };
        let (p, _, _, _) = self.model.evaluate(&state, &state.v, self.link, self.tip)?;
        let grip = forces.iter().all(|&x| x > 0.03);
        let pre = add(self.goal, [0., 0., self.clearance]);
        let end = add(self.goal, [0., 0., self.height]);
        use Stage::*;
        if matches!(self.phase, Lift | Hold) {
            self.loss = if grip { 0. } else { self.loss + self.period };
            if self.loss > 0.12 {
                self.phase = Lost
            }
        }
        let (from, to, duration, next) = match self.phase {
            Approach => (self.start, pre, 1.15, Descend),
            Descend => (pre, self.goal, 0.85, Close),
            Close => {
                self.stable = if grip { self.stable + self.period } else { 0. };
                if self.time > 0.9 {
                    self.phase = Miss;
                    return Ok(None);
                }
                (self.goal, self.goal, 0.32, Lift)
            }
            Lift => (self.goal, end, 0.85, Hold),
            Hold => (end, end, 0.25, Done),
            Done | Miss | Lost => return Ok(None),
        };
        let delta = sub(p, to);
        let reached = dot(delta, delta) < 0.0025_f64.powi(2);
        if self.time > duration + 0.8 {
            self.phase = Miss;
            return Ok(None);
        }
        if self.time >= duration
            && reached
            && (self.phase != Close || self.stable >= 0.08)
            && (self.phase != Hold || grip)
        {
            self.phase = next;
            self.time = 0.;
            return self.command(state.q, forces);
        }
        let t = ((self.time + self.period) / duration).min(1.);
        let x = t * t * t * (10. + t * (-15. + 6. * t));
        let desired = add(from, mul(sub(to, from), x));
        let mut u = self
            .model
            .solve_tool(&state.q, self.link, self.tip, desired, self.axes)?;
        let (_, _, _, tau) = self.model.evaluate(
            &State {
                q: u.clone(),
                ..state.clone()
            },
            &state.v,
            self.link,
            self.tip,
        )?;
        for (i, l) in self.model.links.iter().enumerate() {
            if self.fingers.contains(&i) {
                u[i] = l.limits[usize::from(matches!(self.phase, Approach | Descend))];
            } else if l.kp > 0. {
                u[i] = (u[i] + tau[i] / l.kp).clamp(l.limits[0], l.limits[1]);
            }
        }
        self.time += self.period;
        Ok(Some((u, p)))
    }
}

/// Feedback uses only slide-axis projections of tactile reactions and encoders.
/// No mass, material, contact identity or payload state enters this controller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GripMode {
    Position,
    Constant,
    Adaptive,
}
#[derive(Default)]
pub struct Grip {
    loaded_side: Option<usize>,
    reversals: u32,
    hold_time: f64,
    normal: [f64; 2],
    shear: [f64; 2],
    extra: f64,
    load: f64,
    shift: V,
}
impl Grip {
    /// World-space contact reactions on the two pads at the previous tick.
    pub fn feedback(
        &mut self,
        controller: &mut Pick,
        q: Vec<f64>,
        force: [V; 2],
        mode: GripMode,
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>, &'static str> {
        let n = controller.model.links.len();
        if q.len() != n
            || !q
                .iter()
                .chain(force.iter().flatten())
                .all(|x| x.is_finite())
        {
            return Err("invalid feedback sample");
        }
        let state = State {
            q,
            v: vec![0.; n],
            tick: 0,
        };
        self.sense(&controller.model, &state, controller.fingers, force);
        self.next(controller, &state, mode, force.map(|v| dot(v, v).sqrt()))
    }
    fn next(
        &mut self,
        controller: &mut Pick,
        state: &State,
        mode: GripMode,
        forces: [f64; 2],
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>, &'static str> {
        if mode != GripMode::Position {
            self.balance(controller, state);
            if controller.phase == Stage::Hold {
                self.hold_time += controller.period;
                if self.hold_time > 1.1 {
                    controller.phase = Stage::Lost;
                    return Ok(None);
                }
                if self.normal.iter().any(|&f| f < 0.03) {
                    controller.time = 0.;
                }
            }
        }
        let Some((action, _)) = controller.command(state.q.clone(), forces)? else {
            return Ok(None);
        };
        let effort = self.action(controller, state, mode)?;
        Ok(Some((action, effort)))
    }

    fn sense(&mut self, m: &Model, state: &State, fingers: [usize; 2], force: [V; 2]) {
        let mut frames = vec![m.root(); m.links.len()];
        m.frames(state, &mut frames);
        for (i, k) in fingers.into_iter().enumerate() {
            let axis = frames[k].axis;
            let normal = dot(force[i], axis);
            self.normal[i] = normal.max(0.);
            let tangential = sub(force[i], mul(axis, normal));
            self.shear[i] = dot(tangential, tangential).sqrt();
        }
        // Filter the vertical wrist reaction to avoid feeding impact spikes back.
        let load = (-(force[0][2] + force[1][2])).clamp(0., 20.);
        self.load += 0.35 * (load - self.load);
    }
    // A coupled gripper cannot close the far pad if the near pad is blocked.
    // Translate the wrist toward the loaded pad, bounded by 8 mm of travel.
    fn balance(&mut self, controller: &mut Pick, state: &State) {
        if controller.phase != Stage::Close {
            return;
        }
        let [a, b] = self.normal;
        if a.max(b) < 0.1 || a.min(b) > 0.1 {
            return;
        }
        let mut frames = vec![controller.model.root(); state.q.len()];
        controller.model.frames(state, &mut frames);
        let side = usize::from(b > a);
        // A change of loaded pad brackets the center. Bisect the correction
        // on reversal to avoid a two-sample limit cycle at fixed wrist speed.
        if self
            .loaded_side
            .replace(side)
            .is_some_and(|last| last != side)
        {
            self.reversals = (self.reversals + 1).min(6);
        }
        let axis = frames[controller.fingers[side]].axis;
        let step = 0.012 * controller.period / (1u32 << self.reversals) as f64;
        let next = add(self.shift, mul(axis, step));
        if dot(next, next) <= 0.008_f64.powi(2) {
            controller.goal = add(controller.goal, sub(next, self.shift));
            self.shift = next;
        }
    }
    fn action(
        &mut self,
        controller: &Pick,
        state: &State,
        mode: GripMode,
    ) -> Result<Vec<f64>, &'static str> {
        let mut u = vec![0.; state.q.len()];
        let paired = self.normal.iter().all(|&f| f > 0.03);
        if mode == GripMode::Position
            || !matches!(controller.phase, Stage::Close | Stage::Lift | Stage::Hold)
        {
            return Ok(u);
        }
        if paired {
            // Limit the loading rate and retain the peak request until release.
            // The margin is a controller setting independent of scene friction.
            let required = if controller.phase == Stage::Close {
                2.
            } else {
                (self.shear[0].max(self.shear[1]) / 0.40).max(2.)
            };
            let deficit = required - self.normal[0].min(self.normal[1]);
            let target = if mode == GripMode::Constant {
                12.
            } else {
                (self.extra + deficit).clamp(0., 12.)
            };
            self.extra += (target - self.extra).clamp(0., controller.period * 90.);
        }
        for i in controller.fingers {
            u[i] = -self.extra;
        }
        if mode == GripMode::Adaptive && matches!(controller.phase, Stage::Lift | Stage::Hold) {
            let (_, _, jac, _) = controller.model.evaluate(
                state,
                &vec![0.; u.len()],
                controller.link,
                controller.tip,
            )?;
            for (i, j) in jac.iter().enumerate() {
                if !controller.fingers.contains(&i) {
                    u[i] = j[2] * self.load;
                }
            }
        }
        Ok(u)
    }
}

/// One independent sensor/control rollout. Truth channels in the returned
/// samples are for offline scoring and never fed back to the controller.
pub struct Trial {
    pub world: contact::World,
    pub camera: camera::Camera,
    pub bounds: [V; 2],
    pub link: usize,
    pub tip: V,
    pub fingers: [usize; 2],
    pub clearance: f64,
    pub lift: f64,
    pub mode: GripMode,
}
pub struct Sample {
    pub stage: &'static str,
    pub action: Vec<f64>,
    pub forces: [f64; 2],
    pub effort: Vec<f64>,
    pub shift: V,
    pub normal: [f64; 2],
    pub shear: [f64; 2],
    pub q: Vec<f64>,
    pub v: Vec<f64>,
    pub pairs: Vec<[usize; 2]>,
}
pub struct ResultLog {
    pub target: V,
    pub extent: V,
    pub pixels: usize,
    pub status: &'static str,
    pub rows: Vec<Sample>,
}
/// Identical feedback loop for CPU worlds and downloaded CUDA observations.
pub struct PickLoop {
    controller: Pick,
    grip: Grip,
    pads: Vec<Option<usize>>,
    forces: [f64; 2],
    log: ResultLog,
}
impl Trial {
    pub fn begin(&self) -> Result<PickLoop, &'static str> {
        let world = &self.world;
        let camera = &self.camera;
        let image = camera.render(world, &vec![[0.5; 3]; world.part_count()])?;
        let depth: Vec<_> = image
            .depth
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
            .collect();
        let (target, extent, pixels) = locate(
            &depth,
            [camera.width, camera.height],
            camera.intrinsics,
            camera.origin,
            camera.axes,
            self.bounds,
        )?;
        let dt = world.model.dt;
        let controller = Pick::new(
            world.model.clone(),
            world.state.q.clone(),
            self.link,
            self.tip,
            self.fingers,
            target,
            self.clearance,
            self.lift,
            dt * 10.,
        )?;
        let mut pads = vec![None; world.part_count()];
        for (i, b) in world.bodies().iter().enumerate() {
            pads[world.part(i)] = self.fingers.iter().position(|&k| Some(k) == b.link);
        }

        Ok(PickLoop {
            controller,
            grip: Grip::default(),
            pads,
            forces: [0.; 2],
            log: ResultLog {
                target,
                extent,
                pixels,
                status: "ready",
                rows: vec![],
            },
        })
    }
    pub fn simulate(&mut self) -> Result<ResultLog, &'static str> {
        let mut runner = self.begin()?;
        for _ in 0..600 {
            let Some((action, effort)) = runner.command(self)? else {
                break;
            };
            self.world.advance_drive(&action, Some(&effort), 10)?;
            runner.observe(self, action, effort);
        }
        Ok(runner.finish())
    }
}
impl PickLoop {
    pub fn command(&mut self, trial: &Trial) -> Result<Option<(Vec<f64>, Vec<f64>)>, &'static str> {
        self.grip.next(
            &mut self.controller,
            &trial.world.state,
            trial.mode,
            self.forces,
        )
    }
    pub fn observe(&mut self, trial: &Trial, action: Vec<f64>, effort: Vec<f64>) {
        let world = &trial.world;
        let dt = world.model.dt;
        let pads = &self.pads;
        let grip = &mut self.grip;
        let controller = &self.controller;
        let rows = &mut self.log.rows;
        let mut net = [[0.; 3]; 2];
        let mut pairs = vec![];
        for c in &world.contacts {
            if let Some(i) = pads[c.a] {
                net[i] = sub(net[i], c.impulse)
            }
            if let Some(i) = pads[c.b] {
                net[i] = add(net[i], c.impulse)
            }
            if dot(c.impulse, c.impulse) > 1e-18 && !pairs.contains(&[c.a, c.b]) {
                pairs.push([c.a, c.b])
            }
        }
        self.forces = net.map(|f| dot(f, f).sqrt() / dt);
        grip.sense(
            &world.model,
            &world.state,
            trial.fingers,
            net.map(|f| mul(f, 1. / dt)),
        );
        let mut q = world.state.q.clone();
        let mut v = world.state.v.clone();
        for b in world.bodies().iter().filter(|b| b.mass > 0.) {
            q.extend(b.p);
            q.extend(b.quat);
            v.extend(b.v);
            v.extend(b.w);
        }
        rows.push(Sample {
            stage: controller.stage(),
            effort,
            shift: grip.shift,
            normal: grip.normal,
            shear: grip.shear,
            action,
            forces: self.forces,
            q,
            v,
            pairs,
        });
    }
    pub fn finish(mut self) -> ResultLog {
        self.log.status = self.controller.stage();
        self.log
    }
}
pub fn simulate_batch(
    trials: &mut [Trial],
    workers: usize,
) -> Result<Vec<Result<ResultLog, &'static str>>, &'static str> {
    if trials.is_empty() || trials.len() > 256 || !(1..=64).contains(&workers) {
        return Err("invalid trial or worker count");
    }
    let chunk = trials.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let tasks: Vec<_> = trials
            .chunks_mut(chunk)
            .map(|group| {
                scope.spawn(move || group.iter_mut().map(Trial::simulate).collect::<Vec<_>>())
            })
            .collect();
        let mut logs = vec![];
        for t in tasks {
            logs.extend(t.join().map_err(|_| "pick worker panicked")?);
        }
        Ok(logs)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn synthetic_pinhole() {
        let mut depth = vec![1.; 100];
        let scan = |d: &[f32]| {
            locate(
                d,
                [10, 10],
                [20., 20., 4.5, 4.5],
                [0., 0., 1.],
                [[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]],
                [[-1., -1., 0.], [1., 1., 0.4]],
            )
        };
        assert!(scan(&depth).is_err());
        for x in 3..7 {
            for y in 3..7 {
                depth[y * 10 + x] = 0.75
            }
        }
        let (target, _, n) = scan(&depth).unwrap();
        assert_eq!(target, [0., 0., 0.125]);
        assert_eq!(n, 16);
        depth[33] = f32::NAN;
        assert!(scan(&depth).is_err());
    }
}
