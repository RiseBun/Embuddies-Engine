//! Position-goal episodes for the native transition recorder.
//! The goal-relative score is distinct from the normalized PPO tracking objective.
use crate::native::NativeRuntime;
use emb_world::native::PartInterval;

type ResultT<T> = Result<T, &'static str>;

#[derive(Clone, Debug)]
pub struct PositionTask {
    goal: Vec<f64>,
    tolerance: f64,
    horizon: u64,
    decimation: usize,
    level: f64,
    count: u64,
    origin: std::sync::Weak<()>,
    epoch: u64,
    tick: u64,
    done: bool,
    hold: u64,
    streak: u64,
    velocity: Option<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct Transition {
    pub reward: f64,
    pub success: bool,
    pub truncated: bool,
    pub count: u64,
    pub next_level: f64,
}

#[derive(Debug)]
pub struct Trial {
    pub last: Transition,
    pub cumulative: f64,
    pub steps: usize,
    pub q: Vec<f64>,
}

fn score(q: &[f64], goal: &[f64], tol: f64) -> (f64, bool) {
    let mut squared = 0.;
    let mut ok = true;
    for (&x, &y) in q.iter().zip(goal) {
        let error = (x - y) / y.abs().max(1e-6);
        squared += error * error;
        ok &= error.abs() <= tol;
    }
    (-squared.sqrt(), ok)
}

fn finish(reward: f64, success: bool, count: u64, horizon: u64, level: f64) -> Transition {
    let truncated = !success && count >= horizon;
    let next_level = if success {
        (level + 0.25).min(1.)
    } else if truncated {
        (level - 0.25).max(0.)
    } else {
        level
    };
    Transition {
        reward,
        success,
        truncated,
        count,
        next_level,
    }
}

impl PositionTask {
    pub fn new(
        runtime: &NativeRuntime,
        goal: Vec<f64>,
        tolerance: f64,
        horizon: u64,
        decimation: usize,
        level: f64,
    ) -> ResultT<Self> {
        if goal.is_empty() || !runtime.world().valid_target(&goal) {
            return Err("expected one reachable goal per driven joint");
        }
        if !tolerance.is_finite()
            || tolerance < 0.
            || horizon == 0
            || !(1..=100000).contains(&decimation)
            || !(0.0..=1.0).contains(&level)
        {
            return Err("invalid tolerance, horizon, decimation or curriculum level");
        }
        let tick = runtime.world().state.tick;
        horizon
            .checked_mul(decimation as u64)
            .and_then(|n| tick.checked_add(n))
            .ok_or("task tick overflow")?;
        Ok(Self {
            goal,
            tolerance,
            horizon,
            decimation,
            level,
            count: 0,
            origin: runtime.lineage(),
            epoch: runtime.epoch(),
            tick,
            done: false,
            hold: 1,
            streak: 0,
            velocity: None,
        })
    }
    pub fn settling(mut self, hold: u64, velocity: Option<Vec<f64>>) -> ResultT<Self> {
        if self.count != 0
            || hold == 0
            || hold > self.horizon
            || velocity.as_ref().is_some_and(|v| {
                v.len() != self.goal.len() || v.iter().any(|x| !x.is_finite() || *x < 0.)
            })
        {
            return Err("invalid hold steps or velocity tolerances");
        }
        self.hold = hold;
        self.velocity = velocity;
        Ok(self)
    }
    fn check(&self, runtime: &NativeRuntime) -> ResultT<()> {
        if self.done {
            return Err("episode finished");
        }
        if !self.origin.ptr_eq(&runtime.lineage())
            || runtime.epoch() != self.epoch
            || runtime.world().state.tick != self.tick
            || runtime.paused()
        {
            return Err("paused or stale episode");
        }
        Ok(())
    }
    pub fn step(
        &mut self,
        runtime: &mut NativeRuntime,
        u: &[f64],
    ) -> ResultT<(Transition, Vec<PartInterval>)> {
        self.check(runtime)?;
        if !runtime.world().valid_target(u) {
            return Err("invalid action");
        }
        let end = self.tick + self.decimation as u64;
        let parts = runtime.control_interval(u, None, self.decimation, self.epoch, end - 1)?;
        let state = &runtime.world().state;
        let (reward, inside) = score(&state.q, &self.goal, self.tolerance);
        let slow = self
            .velocity
            .as_ref()
            .is_none_or(|limits| state.v.iter().zip(limits).all(|(v, lim)| v.abs() <= *lim));
        self.streak = if inside && slow { self.streak + 1 } else { 0 };
        let success = self.streak >= self.hold;
        self.tick = end;
        self.count += 1;
        let row = finish(reward, success, self.count, self.horizon, self.level);
        self.done = success || row.truncated;
        Ok((row, parts))
    }

    /// Receding-horizon position proposals. Hold an interpolated (or
    /// extrapolated) target for the first interval, then track the goal.
    pub fn propose(
        &self,
        runtime: &NativeRuntime,
        lookahead: usize,
        workers: usize,
    ) -> ResultT<(Vec<f64>, usize, Vec<Trial>)> {
        self.check(runtime)?;
        if !(1..=128).contains(&lookahead) || lookahead > 100000 / self.decimation {
            return Err("invalid lookahead");
        }
        let length = lookahead.min((self.horizon - self.count).min(128) as usize);
        let mut paths = Vec::new();
        // Direct tracking first so identical outcomes use the simplest command.
        for gain in [1., 0., 0.25, 0.5, 0.75, 1.25, 1.5, 2.] {
            let mut path = vec![self.goal.clone(); length];
            if gain != 1. {
                for (target, x) in path[0].iter_mut().zip(&runtime.world().state.q) {
                    *target = x + gain * (*target - x);
                }
                runtime.world().clamp_target(&mut path[0])?;
            }
            paths.push(path);
        }
        let trials = self.evaluate(runtime, &paths, workers)?;
        let mut best = 0;
        for (i, t) in trials.iter().enumerate().skip(1) {
            let b = &trials[best];
            if (t.last.success && !b.last.success)
                || (t.last.success == b.last.success && t.cumulative > b.cumulative)
            {
                best = i;
            }
        }
        Ok((paths[best][0].clone(), best, trials))
    }
    /// All candidates begin at the same live state. A trial may end before
    /// exhausting its path. Results retain input order regardless of scheduling.
    pub fn evaluate(
        &self,
        runtime: &NativeRuntime,
        paths: &[Vec<Vec<f64>>],
        workers: usize,
    ) -> ResultT<Vec<Trial>> {
        self.check(runtime)?;
        if !(1..=64).contains(&paths.len()) || !(1..=64).contains(&workers) {
            return Err("invalid trial count or workers");
        }
        for path in paths {
            if path.is_empty()
                || path.len() > 100000 / self.decimation
                || path.iter().any(|u| !runtime.world().valid_target(u))
            {
                return Err("invalid trial path");
            }
        }
        std::thread::scope(|scope| {
            let mut jobs = Vec::new();
            for chunk in paths.chunks(paths.len().div_ceil(workers)) {
                jobs.push(
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            chunk
                                .iter()
                                .map(|path| {
                                    let mut task = self.clone();
                                    let mut fork = runtime.clone();
                                    let mut cumulative = 0.;
                                    for (i, u) in path.iter().enumerate() {
                                        let (last, _) = task.step(&mut fork, u)?;
                                        cumulative += last.reward;
                                        if task.done || i + 1 == path.len() {
                                            return Ok(Trial {
                                                last,
                                                cumulative,
                                                steps: i + 1,
                                                q: fork.world().state.q.clone(),
                                            });
                                        }
                                    }
                                    Err("empty trial")
                                })
                                .collect::<ResultT<Vec<_>>>()
                        })
                        .map_err(|_| "could not start trial worker")?,
                );
            }
            let mut rows = Vec::with_capacity(paths.len());
            for job in jobs {
                rows.extend(job.join().map_err(|_| "trial worker failed")??)
            }
            Ok(rows)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn relative_error_signed_and_zero_goals() {
        let (r, ok) = score(&[-1., 1e-6], &[-2., 0.], 1.);
        assert!(ok);
        assert_eq!(r, -1.25_f64.sqrt());
        assert!(!score(&[-1., 1e-6], &[-2., 0.], 0.9).1);
    }
    #[test]
    fn success_on_boundary_and_saturation() {
        let row = finish(0., true, 4, 4, 0.9);
        assert!(!row.truncated);
        assert_eq!(row.next_level, 1.);
        assert_eq!(finish(-1., false, 3, 4, 0.3).next_level, 0.3);
        assert_eq!(finish(-1., false, 4, 4, 0.1).next_level, 0.);
    }
}
