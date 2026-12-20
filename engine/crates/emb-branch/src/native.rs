//! Fork the common prediction once and evaluate independent continuations.
use emb_world::native::{coordinates, ContactMetrics, World};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Instant;

pub type Path = Vec<Vec<f64>>;
pub struct Plan {
    pub prefix: Path,
    pub tails: Vec<Path>,
    pub deadline: Instant,
    cancelled: AtomicBool,
}
pub struct Outcome {
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub tick: u64,
    pub contacts: ContactMetrics,
}
pub struct Prediction {
    pub start: Instant,
    pub finish: Instant,
    pub workers: usize,
    pub results: Vec<Outcome>,
}
impl Plan {
    pub fn new(
        prefix: Path,
        tails: Vec<Path>,
        width: usize,
        deadline: Instant,
    ) -> Result<Arc<Self>, &'static str> {
        let h = tails.first().map_or(0, Vec::len);
        if prefix.is_empty()
            || h == 0
            || !(1..=64).contains(&tails.len())
            || h.saturating_add(prefix.len()) > 100000
            || tails.iter().any(|p| p.len() != h)
            || prefix
                .iter()
                .chain(tails.iter().flatten())
                .any(|a| a.len() != width || a.iter().any(|x| !x.is_finite()))
        {
            return Err("invalid branch actions, count or horizon");
        }
        Ok(Arc::new(Self {
            prefix,
            tails,
            deadline,
            cancelled: AtomicBool::new(false),
        }))
    }
    pub fn check(&self) -> Result<(), &'static str> {
        if self.cancelled.load(Ordering::Acquire) || Instant::now() >= self.deadline {
            Err("stale branch decision")
        } else {
            Ok(())
        }
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
    fn simulate(
        &self,
        w: &mut World,
        path: &Path,
        metrics: &mut ContactMetrics,
    ) -> Result<(), &'static str> {
        for action in path {
            self.check()?;
            w.advance(action, 1)?;
            metrics.sample(w);
        }
        Ok(())
    }
    pub fn evaluate(&self, mut base: World) -> Result<Prediction, &'static str> {
        let start = Instant::now();
        let mut shared = ContactMetrics::default();
        self.simulate(&mut base, &self.prefix, &mut shared)?;
        let count = self.tails.len();
        let parallel = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(16);
        let chunk = count.div_ceil(parallel);
        let results = std::thread::scope(|scope| {
            let mut jobs = Vec::new();
            for group in self.tails.chunks(chunk) {
                let (root, metrics) = (&base, &shared);
                let job = std::thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        group
                            .iter()
                            .map(|tail| {
                                let mut w = root.clone();
                                let mut contacts = metrics.clone();
                                self.simulate(&mut w, tail, &mut contacts)?;
                                let (qpos, qvel) = coordinates(&w);
                                Ok(Outcome {
                                    qpos,
                                    qvel,
                                    tick: w.state.tick,
                                    contacts,
                                })
                            })
                            .collect::<Result<Vec<_>, &'static str>>()
                    })
                    .map_err(|_| "cannot start branch worker")?;
                jobs.push(job);
            }
            let mut out = Vec::with_capacity(count);
            for job in jobs {
                out.extend(job.join().map_err(|_| "branch worker panic")??);
            }
            Ok::<_, &'static str>(out)
        })?;
        self.check()?;
        Ok(Prediction {
            start,
            finish: Instant::now(),
            workers: count.div_ceil(chunk),
            results,
        })
    }
}
