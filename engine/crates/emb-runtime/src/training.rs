//! Joint tracking with persistent CPU workers or GPU-resident physics and PPO.
//! Curriculum, held-out evaluation tasks and policy serialization are shared.
pub mod goals;
use emb_agent::{
    curriculum::{Curriculum, Reset},
    ppo::{Policy, Ppo},
    tracking::{Batch, Summary, Task},
};
use emb_cuda::{learner::ResidentPpo, physics::ContactModule};
use emb_world::{native::World, scene::Scene};
use std::{
    sync::mpsc::{self, Receiver, Sender},
    thread::{self, JoinHandle},
};
type R<T> = Result<T, String>;
pub const HORIZON: usize = 32;
pub const STRIDE: usize = 10;
type States = Vec<(Vec<f64>, Vec<f64>)>;
enum Command {
    Reset,
    Advance(Vec<Vec<f64>>, usize),
}
struct Worker {
    tx: Sender<Command>,
    rx: Receiver<R<States>>,
    join: JoinHandle<()>,
    size: usize,
}
struct Pool {
    workers: Vec<Worker>,
    state: States,
}
impl Drop for Pool {
    fn drop(&mut self) {
        for w in self.workers.drain(..) {
            drop(w.tx);
            let _ = w.join.join();
        }
    }
}
impl Pool {
    fn new(scenes: &[Scene], count: usize, workers: usize) -> R<Self> {
        let mut pool = Self {
            workers: vec![],
            state: vec![],
        };
        let chunk = count.div_ceil(workers);
        for start in (0..count).step_by(chunk) {
            let originals: Vec<World> = (start..count.min(start + chunk))
                .map(|i| scenes[i % scenes.len()].world.clone())
                .collect();
            let size = originals.len();
            let (tx, inputs) = mpsc::channel();
            let (outputs, rx) = mpsc::channel();
            let join = thread::Builder::new()
                .name(format!("emb-env-{start}"))
                .spawn(move || {
                    let mut worlds = Vec::new();
                    for cmd in inputs {
                        let result = (|| -> R<States> {
                            match cmd {
                                Command::Reset => worlds.clone_from(&originals),
                                Command::Advance(actions, steps) => {
                                    if actions.len() != worlds.len() {
                                        return Err("invalid lane count".into());
                                    }
                                    for (world, a) in worlds.iter_mut().zip(actions) {
                                        world.advance(&a, steps)?;
                                    }
                                }
                            }
                            Ok(worlds
                                .iter()
                                .map(|w| (w.state.q.clone(), w.state.v.clone()))
                                .collect())
                        })();
                        if outputs.send(result).is_err() {
                            break;
                        }
                    }
                })
                .map_err(|e| e.to_string())?;
            pool.workers.push(Worker { tx, rx, join, size });
        }
        Ok(pool)
    }
    fn gather(&mut self) -> R<()> {
        self.state.clear();
        for w in &self.workers {
            self.state
                .extend(w.rx.recv().map_err(|_| "worker exited")??)
        }
        Ok(())
    }
    fn reset(&mut self) -> R<()> {
        for w in &self.workers {
            w.tx.send(Command::Reset).map_err(|_| "worker exited")?;
        }
        self.gather()
    }
}
impl Batch for Pool {
    fn shape(&self) -> (usize, usize) {
        (self.state.len(), self.state[0].0.len())
    }
    fn joints(&self, i: usize) -> (&[f64], &[f64]) {
        (&self.state[i].0, &self.state[i].1)
    }
    fn advance(&mut self, u: &[Vec<f64>], steps: usize) -> R<()> {
        if u.len() != self.state.len() {
            return Err("invalid action batch".into());
        }
        let mut offset = 0;
        for w in &self.workers {
            w.tx.send(Command::Advance(u[offset..offset + w.size].to_vec(), steps))
                .map_err(|_| "worker exited")?;
            offset += w.size;
        }
        self.gather()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub joints: Vec<String>,
    pub limits: Vec<[f64; 2]>,
    pub dt: f64,
}
impl Layout {
    pub fn read(s: &Scene) -> R<Self> {
        let limits = s.world.drive_limits();
        if limits.is_empty() || limits.len() != s.joints.len() {
            return Err("expected driven joints".into());
        }
        if s.world.initial_penetration() > 0.002 {
            return Err("initial penetration exceeds 2 mm".into());
        }
        Ok(Self {
            joints: s.joints.clone(),
            limits,
            dt: s.dt,
        })
    }
    fn task(&self, r: Reset, perturb: bool) -> Task {
        let flat = |a: Vec<Vec<f32>>| a.into_iter().flatten().map(f64::from).collect();
        Task {
            center: self.limits.iter().map(|[l, h]| (l + h) * 0.5).collect(),
            scale: self.limits.iter().map(|[l, h]| (h - l) * 0.5).collect(),
            goals: r.goals.into_iter().flatten().collect(),
            drive: perturb.then(|| (flat(r.gains), flat(r.biases))),
            steps: STRIDE,
            horizon: HORIZON,
        }
    }
}
pub struct Round {
    pub number: usize,
    pub reward: f64,
    pub loss: [f64; 4],
    pub levels: Vec<u8>,
    pub wins: Vec<usize>,
    pub next: Vec<u8>,
}
pub struct Metrics {
    pub held: usize,
    pub mae: f64,
    pub reward: f64,
}
pub struct Training {
    pub before: [Metrics; 2],
    pub after: [Metrics; 2],
    pub policy: Vec<u8>,
    pub layout: Layout,
    pub workers: usize,
    pub gpu: Option<String>,
    pub training_upload: usize,
    pub training_download: usize,
    /// Seconds measured on the host, including driver synchronization.
    pub timing: TrainingTiming,
    pub screened: goals::Screen,
}
#[derive(Default)]
pub struct TrainingTiming {
    pub module: f64,
    pub baseline: f64,
    pub setup: f64,
    pub rounds: f64,
    pub checkpoint: f64,
    pub evaluation: f64,
}
fn evaluate(pool: &mut dyn Batch, policy: &Policy, task: &Task) -> R<Metrics> {
    score(task.evaluate(pool, policy)?, task, pool.shape().0)
}
fn score(summary: Summary, task: &Task, n: usize) -> R<Metrics> {
    let Summary {
        mean_reward,
        tail,
        positions,
    } = summary;
    let held = (0..n)
        .filter(|&i| tail.chunks_exact(n).all(|row| row[i] != 0))
        .count();
    let mae = positions
        .iter()
        .zip(&task.goals)
        .map(|(x, &g)| (x - f64::from(g)).abs())
        .sum::<f64>()
        / positions.len() as f64;
    Ok(Metrics {
        held,
        mae,
        reward: mean_reward,
    })
}

pub fn train(
    scenes: &[Scene],
    evaluation: &Scene,
    n: usize,
    workers: usize,
    updates: usize,
    seed: u64,
    log: impl FnMut(Round) -> R<()>,
) -> R<Training> {
    train_with(scenes, evaluation, n, workers, updates, seed, None, log)
}
#[allow(clippy::too_many_arguments)]
pub fn train_with(
    scenes: &[Scene],
    evaluation: &Scene,
    n: usize,
    workers: usize,
    updates: usize,
    seed: u64,
    cuda: Option<i32>,
    log: impl FnMut(Round) -> R<()>,
) -> R<Training> {
    train_configured(
        scenes, evaluation, n, workers, updates, seed, cuda, false, false, log,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn train_configured(
    scenes: &[Scene],
    evaluation: &Scene,
    n: usize,
    workers: usize,
    updates: usize,
    seed: u64,
    cuda: Option<i32>,
    screened_goals: bool,
    residual: bool,
    mut log: impl FnMut(Round) -> R<()>,
) -> R<Training> {
    let mut screened = goals::Screen::default();
    let limit = if cuda.is_some() { 4096 } else { 256 };
    if !(1..=limit).contains(&n)
        || !(1..=64).contains(&workers)
        || !(1..=100000).contains(&updates)
        || scenes.is_empty()
        || scenes.len() > n
    {
        return Err("invalid worlds, workers, updates or training scene count".into());
    }
    let layout = Layout::read(evaluation)?;
    for s in scenes {
        if Layout::read(s)? != layout {
            return Err("incompatible joints, limits or timestep".into());
        }
    }
    let d = layout.joints.len();
    let learner = Ppo::new_tracking(d, n, HORIZON, seed, residual)?;
    let mut course = Curriculum::new(n, d, scenes.len(), seed)?;
    let probe = Curriculum::new(n, d, 1, seed.wrapping_add(10000))?;
    let mut check = probe.stress();
    if screened_goals {
        goals::screen(
            std::slice::from_ref(evaluation),
            &layout,
            &mut check,
            seed,
            u32::MAX,
            &[8],
            true,
        )?;
    }
    let mut disturbed = probe.stress();
    disturbed.goals.clone_from(&check.goals);
    let normal = layout.task(check, false);
    let stress = layout.task(disturbed, true);
    let start = std::time::Instant::now();
    let module = cuda.map(ContactModule::load).transpose()?;
    let mut timing = TrainingTiming {
        module: start.elapsed().as_secs_f64(),
        ..Default::default()
    };
    let assess = |p: &Policy| -> R<[Metrics; 2]> {
        if let Some(m) = &module {
            let mut pool = m.batch(&[&evaluation.world], n)?;
            let baseline = evaluate(&mut pool, p, &normal)?;
            pool.reset()?;
            Ok([baseline, evaluate(&mut pool, p, &stress)?])
        } else {
            let mut pool = Pool::new(std::slice::from_ref(evaluation), n, workers)?;
            pool.reset()?;
            let baseline = evaluate(&mut pool, p, &normal)?;
            pool.reset()?;
            Ok([baseline, evaluate(&mut pool, p, &stress)?])
        }
    };
    let start = std::time::Instant::now();
    let before = assess(learner.policy())?;
    timing.baseline = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    let mut gpu = None;
    let mut actual = 0;
    let mut training_upload = 0;
    let mut training_download = 0;
    enum Engine {
        Cpu(Pool, Ppo),
        Cuda(ResidentPpo),
    }
    let mut engine = if let Some(m) = &module {
        drop(learner);
        let worlds = scenes.iter().map(|s| &s.world).collect::<Vec<_>>();
        let run = ResidentPpo::tracking(m.batch(&worlds, n)?, HORIZON, seed, residual)?;
        gpu = Some(run.name().to_owned());
        Engine::Cuda(run)
    } else {
        let pool = Pool::new(scenes, n, workers)?;
        actual = pool.workers.len();
        Engine::Cpu(pool, learner)
    };
    timing.setup = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    for i in 0..updates {
        let levels = course.levels();
        let mut reset = course.begin()?;
        if screened_goals {
            let s = goals::screen(scenes, &layout, &mut reset, seed, i as u32, &levels, true)?;
            screened.tested += s.tested;
            screened.blocked += s.blocked;
            screened.replacements += s.replacements;
            screened.endpoint_overlap += s.endpoint_overlap;
            screened.attempts += s.attempts;
        }
        let task = layout.task(reset, true);
        let t = i as f64;
        let total = updates as f64;
        let std = 0.32 * (1. - 0.85 * t / total);
        let lr = 0.003 * (1. - 0.9 * t / total);
        let (reward, tail, loss) = match &mut engine {
            Engine::Cpu(pool, learner) => {
                pool.reset()?;
                let summary = learner.rollout(&task, pool, std)?;
                (summary.mean_reward, summary.tail, learner.update(lr)?)
            }
            Engine::Cuda(trainer) => {
                let (reward, tail, _, loss, up, down) = trainer.train(&task, std, lr)?;
                training_upload += up;
                training_download += down;
                (reward, tail, loss)
            }
        };
        let wins = course.finish(&tail)?;
        log(Round {
            number: i + 1,
            reward,
            loss,
            levels,
            wins,
            next: course.levels(),
        })?;
    }
    timing.rounds = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    let policy = match &engine {
        Engine::Cpu(_, learner) => learner.policy().encode(),
        Engine::Cuda(trainer) => trainer.checkpoint()?,
    };
    drop(engine);
    timing.checkpoint = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    let after = assess(&Policy::decode(&policy)?)?;
    timing.evaluation = start.elapsed().as_secs_f64();
    Ok(Training {
        before,
        after,
        layout,
        policy,
        workers: actual,
        gpu,
        training_upload,
        training_download,
        timing,
        screened,
    })
}

/// Convert a normalized actor into joint position targets at the same control rate as training.
pub fn rollout(scene: &mut Scene, goal: &[f64], policy: &Policy, steps: usize) -> R<Vec<Vec<f64>>> {
    let layout = Layout::read(scene)?;
    if !(1..=10000).contains(&steps)
        || !scene.world.valid_target(goal)
        || policy.dof() != goal.len()
    {
        return Err("invalid policy, goal or step count".into());
    }
    let control = TrackingControl::new(&layout, goal, policy)?;
    let mut actions = Vec::with_capacity(steps);
    for _ in 0..steps {
        let u = control.action(&scene.world)?;
        scene.world.advance(&u, STRIDE)?;
        actions.push(u);
    }
    Ok(actions)
}

/// Stateful simulation stays with the caller; this controller is read-only.
pub struct TrackingControl<'a> {
    policy: &'a Policy,
    goal: Vec<f64>,
    center: Vec<f64>,
    scale: Vec<f64>,
}
impl<'a> TrackingControl<'a> {
    pub fn new(layout: &Layout, goal: &[f64], policy: &'a Policy) -> R<Self> {
        if goal.len() != layout.limits.len()
            || goal.len() != policy.dof()
            || goal
                .iter()
                .zip(&layout.limits)
                .any(|(&x, [lo, hi])| !x.is_finite() || x < *lo || x > *hi)
        {
            return Err("tracking layout or goal mismatch".into());
        }
        Ok(Self {
            policy,
            goal: goal.to_vec(),
            center: layout.limits.iter().map(|[a, b]| 0.5 * (a + b)).collect(),
            scale: layout.limits.iter().map(|[a, b]| 0.5 * (b - a)).collect(),
        })
    }
    pub fn action(&self, world: &World) -> R<Vec<f64>> {
        let (scale, center, goal) = (&self.scale, &self.center, &self.goal);
        let d = goal.len();
        let s = &world.state;
        if s.q.len() != d || s.v.len() != d {
            return Err("wrong tracking state dimension".into());
        }
        let mut x = vec![0.; 3 * d];
        for j in 0..d {
            x[j] = ((s.q[j] - center[j]) / scale[j]) as f32 as f64;
            x[j + d] = (s.v[j] / scale[j] * 0.1) as f32 as f64;
            x[j + 2 * d] = ((goal[j] - center[j]) / scale[j]) as f32 as f64;
        }
        let mut u = self.policy.predict(&x)?;
        for j in 0..d {
            u[j] = center[j] + u[j] * scale[j];
        }
        Ok(u)
    }
}

pub struct AuditScore {
    pub completed: usize,
    pub failures: Vec<(usize, String)>,
    pub metrics: Option<Metrics>,
}
struct Single(World);
impl Batch for Single {
    fn shape(&self) -> (usize, usize) {
        (1, self.0.state.q.len())
    }
    fn joints(&self, lane: usize) -> (&[f64], &[f64]) {
        assert_eq!(lane, 0);
        (&self.0.state.q, &self.0.state.v)
    }
    fn advance(&mut self, actions: &[Vec<f64>], steps: usize) -> R<()> {
        Ok(self.0.advance(&actions[0], steps)?)
    }
}
fn audit_score(
    world: &World,
    task: &Task,
    p: Option<&Policy>,
    n: usize,
    workers: usize,
) -> R<AuditScore> {
    let d = world.state.q.len();
    task.validate(n, d)?;
    if p.is_some_and(|x| x.dof() != d) {
        return Err("invalid policy dimensions".into());
    }
    // Each trial owns its own state. One invalid trajectory cannot discard
    // its peers or be counted as a success. Reduce in deterministic lane order.
    let trial = |lane: usize| -> R<Metrics> {
        let r = lane * d..(lane + 1) * d;
        let single = Task {
            center: task.center.clone(),
            scale: task.scale.clone(),
            goals: task.goals[r.clone()].to_vec(),
            drive: task
                .drive
                .as_ref()
                .map(|(g, b)| (g[r.clone()].to_vec(), b[r].to_vec())),
            steps: task.steps,
            horizon: task.horizon,
        };
        let mut pool = Single(world.clone());
        match p {
            Some(policy) => evaluate(&mut pool, policy, &single),
            None => score(single.servo(&mut pool)?, &single, 1),
        }
    };
    let chunk = n.div_ceil(workers);
    let rows = thread::scope(|scope| -> R<Vec<R<Metrics>>> {
        let mut joins = Vec::new();
        for start in (0..n).step_by(chunk) {
            let range = start..(start + chunk).min(n);
            joins.push(
                thread::Builder::new()
                    .spawn_scoped(scope, move || range.map(trial).collect::<Vec<_>>())
                    .map_err(|e| e.to_string())?,
            );
        }
        let mut results = vec![];
        for j in joins {
            results.extend(j.join().map_err(|_| "audit worker panic")?);
        }
        Ok(results)
    })?;
    let mut failures = vec![];
    let mut total = Metrics {
        held: 0,
        mae: 0.,
        reward: 0.,
    };
    for (lane, row) in rows.into_iter().enumerate() {
        match row {
            Ok(m) => {
                total.held += m.held;
                total.mae += m.mae;
                total.reward += m.reward;
            }
            Err(reason) => failures.push((lane, reason)),
        }
    }
    let completed = n - failures.len();
    let metrics = if completed == 0 {
        None
    } else {
        total.mae /= completed as f64;
        total.reward /= completed as f64;
        Some(total)
    };
    Ok(AuditScore {
        completed,
        failures,
        metrics,
    })
}
pub struct Audit {
    pub screen: goals::Screen,
    pub goals: Vec<f32>,
    pub servo: [AuditScore; 2],
    pub policies: Vec<[AuditScore; 2]>,
}
/// Always use an independent CPU pool and identical initial states for
/// direct servo and all checkpoints, including device-trained policies.
pub fn audit(
    scene: &Scene,
    policies: &[Policy],
    n: usize,
    workers: usize,
    seed: u64,
    replace: bool,
) -> R<Audit> {
    if !(1..=256).contains(&n) || !(1..=64).contains(&workers) {
        return Err("invalid audit size".into());
    }
    let layout = Layout::read(scene)?;
    let scenes = std::slice::from_ref(scene);
    let probe = Curriculum::new(n, layout.joints.len(), 1, seed.wrapping_add(10000))?;
    let mut normal = probe.stress();
    let screen = goals::screen(scenes, &layout, &mut normal, seed, u32::MAX, &[8], replace)?;
    let mut perturb = probe.stress();
    perturb.goals.clone_from(&normal.goals);
    let a = layout.task(normal, false);
    let b = layout.task(perturb, true);
    let run = |task: &Task, p: Option<&Policy>| audit_score(&scene.world, task, p, n, workers);
    let servo = [run(&a, None)?, run(&b, None)?];
    let mut results = vec![];
    for p in policies {
        results.push([run(&a, Some(p))?, run(&b, Some(p))?]);
    }
    Ok(Audit {
        screen,
        goals: a.goals,
        servo,
        policies: results,
    })
}
