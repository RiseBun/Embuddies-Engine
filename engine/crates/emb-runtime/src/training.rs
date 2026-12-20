//! Joint tracking with persistent CPU workers or GPU-resident physics and PPO.
//! Curriculum, held-out evaluation tasks and policy serialization are shared.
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
    let Summary {
        mean_reward,
        tail,
        positions,
    } = task.evaluate(pool, policy)?;
    let n = pool.shape().0;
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
    mut log: impl FnMut(Round) -> R<()>,
) -> R<Training> {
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
    let learner = Ppo::new(d, n, HORIZON, seed)?;
    let mut course = Curriculum::new(n, d, scenes.len(), seed)?;
    let probe = Curriculum::new(n, d, 1, seed.wrapping_add(10000))?;
    let normal = layout.task(probe.stress(), false);
    let stress = layout.task(probe.stress(), true);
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
        let run = ResidentPpo::new(m.batch(&worlds, n)?, HORIZON, seed)?;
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
        let task = layout.task(course.begin()?, true);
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
