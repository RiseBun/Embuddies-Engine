//! Single writer. Only a valid ticket can execute its frozen prefix and commit
//! one continuation action. Predictions own copies, never a writable world.
use emb_branch::native::{Path, Plan, Prediction};
use emb_world::native::{Session, Snapshot, World};
use std::sync::{
    mpsc::{sync_channel, Receiver},
    Arc, Mutex, OnceLock, Weak,
};
use std::time::{Duration, Instant};

pub struct NativeRuntime {
    session: Session,
    active: Option<Weak<Plan>>,
}
type ResultT<T> = Result<T, &'static str>;
pub struct Decision {
    plan: Arc<Plan>,
    base: u64,
    epoch: u64,
    steps: Mutex<Vec<Instant>>,
    rx: Mutex<Receiver<ResultT<Prediction>>>,
    prediction: OnceLock<ResultT<Prediction>>,
}
impl Decision {
    pub fn wait(&self) -> ResultT<&Prediction> {
        self.plan.check()?;
        let result = self.prediction.get_or_init(|| {
            let remaining = self.plan.deadline.saturating_duration_since(Instant::now());
            self.rx
                .lock()
                .map_err(|_| "branch lock")?
                .recv_timeout(remaining)
                .map_err(|_| "stale branch decision or worker exited")?
        });
        self.plan.check()?;
        result.as_ref().map_err(|e| *e)
    }
    pub fn overlap(&self) -> usize {
        match self.prediction.get() {
            Some(Ok(p)) => self
                .steps
                .lock()
                .unwrap()
                .iter()
                .filter(|&&s| p.start <= s && s <= p.finish)
                .count(),
            _ => 0,
        }
    }
    pub fn cancel(&self) {
        self.plan.cancel();
    }
}
impl Drop for Decision {
    fn drop(&mut self) {
        self.cancel();
    }
}
impl Drop for NativeRuntime {
    fn drop(&mut self) {
        self.invalidate();
    }
}
impl Clone for NativeRuntime {
    fn clone(&self) -> Self {
        Self {
            session: self.session.clone(),
            active: None,
        }
    }
}
impl std::ops::Deref for NativeRuntime {
    type Target = Session;
    fn deref(&self) -> &Session {
        &self.session
    }
}
impl NativeRuntime {
    pub fn new(w: World) -> Self {
        Self {
            session: Session::new(w),
            active: None,
        }
    }
    fn invalidate(&mut self) {
        if let Some(p) = self.active.take().and_then(|w| w.upgrade()) {
            p.cancel();
        }
    }
    pub fn pause(&mut self, paused: bool) {
        self.invalidate();
        self.session.pause(paused);
    }
    pub fn drive(
        &mut self,
        u: &[f64],
        effort: Option<&[f64]>,
        epoch: u64,
        until: u64,
    ) -> ResultT<()> {
        self.session.drive(u, effort, epoch, until)?;
        self.invalidate();
        Ok(())
    }
    pub fn control_interval(
        &mut self,
        u: &[f64],
        effort: Option<&[f64]>,
        steps: usize,
        epoch: u64,
        until: u64,
    ) -> ResultT<Vec<emb_world::native::PartInterval>> {
        let parts = self
            .session
            .control_interval(u, effort, steps, epoch, until)?;
        self.invalidate();
        Ok(parts)
    }
    pub fn restore(&mut self, s: &Snapshot) -> ResultT<()> {
        self.session.restore(s)?;
        self.invalidate();
        Ok(())
    }
    pub fn predict(&mut self, prefix: Path, tails: Vec<Path>, ttl: f64) -> ResultT<Decision> {
        if self.paused() {
            return Err("paused world");
        }
        let duration = Duration::try_from_secs_f64(ttl).map_err(|_| "invalid lifetime")?;
        if duration.is_zero() {
            return Err("invalid lifetime");
        }
        let deadline = Instant::now()
            .checked_add(duration)
            .ok_or("invalid lifetime")?;
        let plan = Plan::new(prefix, tails, self.world().state.q.len(), deadline)?;
        let base = self.world().clone();
        let (tx, rx) = sync_channel(1);
        let job = plan.clone();
        plan.check()?;
        std::thread::Builder::new()
            .name("emb-predict".into())
            .spawn(move || {
                let _ = tx.send(job.evaluate(base));
            })
            .map_err(|_| "cannot start predictor")?;
        self.invalidate();
        self.active = Some(Arc::downgrade(&plan));
        Ok(Decision {
            plan,
            base: self.world().state.tick,
            epoch: self.epoch(),
            steps: Mutex::new(vec![]),
            rx: Mutex::new(rx),
            prediction: OnceLock::new(),
        })
    }
    fn check(&self, d: &Decision) -> ResultT<u64> {
        d.plan.check()?;
        let tick = d
            .base
            .checked_add(d.steps.lock().unwrap().len() as u64)
            .ok_or("tick overflow")?;
        if self.epoch() != d.epoch
            || self.world().state.tick != tick
            || !self
                .active
                .as_ref()
                .is_some_and(|p| Weak::ptr_eq(p, &Arc::downgrade(&d.plan)))
        {
            return Err("stale branch decision");
        }
        Ok(tick)
    }
    pub fn prefix_step(&mut self, d: &Decision) -> ResultT<()> {
        let tick = self.check(d)?;
        let a = d
            .plan
            .prefix
            .get(d.steps.lock().unwrap().len())
            .ok_or("prefix exhausted")?;
        self.session.step(a, d.epoch, tick)?;
        d.steps.lock().unwrap().push(Instant::now());
        Ok(())
    }
    pub fn commit(&mut self, d: &Decision, index: usize) -> ResultT<()> {
        let tick = self.check(d)?;
        if d.steps.lock().unwrap().len() != d.plan.prefix.len()
            || !matches!(d.prediction.get(), Some(Ok(_)))
        {
            return Err("branch not ready");
        }
        let action = &d.plan.tails.get(index).ok_or("invalid branch index")?[0];
        let mut next = self.session.clone();
        next.step(action, d.epoch, tick)?;
        d.plan.check()?;
        self.session = next;
        self.invalidate();
        Ok(())
    }
}
