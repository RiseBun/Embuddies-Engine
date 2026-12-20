//! Single-writer contact world with immutable, world-bound snapshots.
use crate::contact::World;
use std::sync::Arc;

#[derive(Clone)]
pub struct Snapshot {
    identity: Arc<()>,
    world: World,
}

#[derive(Clone)]
pub struct Session {
    identity: Arc<()>,
    world: World,
    epoch: u64,
    paused: bool,
}
impl Session {
    pub fn new(world: World) -> Self {
        Self {
            identity: Arc::new(()),
            world,
            epoch: 0,
            paused: false,
        }
    }
    pub fn world(&self) -> &World {
        &self.world
    }
    pub fn lineage(&self) -> std::sync::Weak<()> {
        Arc::downgrade(&self.identity)
    }
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    pub fn paused(&self) -> bool {
        self.paused
    }
    pub fn pause(&mut self, value: bool) {
        self.paused = value;
    }
    pub fn step(&mut self, action: &[f64], epoch: u64, until: u64) -> Result<(), &'static str> {
        self.drive(action, None, epoch, until)
    }
    pub fn drive(
        &mut self,
        action: &[f64],
        effort: Option<&[f64]>,
        epoch: u64,
        until: u64,
    ) -> Result<(), &'static str> {
        if self.paused || epoch != self.epoch || until < self.world.state.tick {
            return Err("paused or stale action");
        }
        self.world.advance_drive(action, effort, 1)
    }
    /// The deadline is inclusive for the tick at which a substep starts.
    pub fn control_interval(
        &mut self,
        u: &[f64],
        effort: Option<&[f64]>,
        steps: usize,
        epoch: u64,
        until: u64,
    ) -> Result<Vec<crate::contact::PartInterval>, &'static str> {
        if !(1..=100000).contains(&steps) {
            return Err("invalid control interval");
        }
        let end = self
            .world
            .state
            .tick
            .checked_add(steps as u64)
            .ok_or("tick overflow")?;
        if self.paused || epoch != self.epoch || end - 1 > until {
            return Err("paused or stale action");
        }
        self.world.control_interval(u, effort, steps)
    }
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            identity: self.identity.clone(),
            world: self.world.clone(),
        }
    }
    fn check(&self, s: &Snapshot) -> Result<(), &'static str> {
        if !Arc::ptr_eq(&self.identity, &s.identity) {
            return Err("snapshot belongs to another world");
        }
        Ok(())
    }
    pub fn restore(&mut self, s: &Snapshot) -> Result<(), &'static str> {
        self.check(s)?;
        self.epoch = self.epoch.checked_add(1).ok_or("epoch overflow")?;
        self.world = s.world.clone();
        Ok(())
    }
    pub fn rollout(
        &self,
        s: &Snapshot,
        paths: &[Vec<Vec<f64>>],
    ) -> Result<Vec<World>, &'static str> {
        self.rollout_drive(s, paths, None)
    }
    pub fn rollout_drive(
        &self,
        s: &Snapshot,
        paths: &[Vec<Vec<f64>>],
        efforts: Option<&[Vec<Vec<f64>>]>,
    ) -> Result<Vec<World>, &'static str> {
        self.check(s)?;
        let steps = paths.first().map_or(0, Vec::len);
        if !(1..=64).contains(&paths.len())
            || !(1..=100000).contains(&steps)
            || paths.iter().any(|p| p.len() != steps)
            || efforts.is_some_and(|e| {
                e.len() != paths.len()
                    || e.iter().any(|p| {
                        p.len() != steps
                            || p.iter().any(|u| {
                                u.len() != s.world.state.q.len() || !u.iter().all(|x| x.is_finite())
                            })
                    })
            })
        {
            return Err("invalid branch count or horizon");
        }
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(16);
        std::thread::scope(|scope| {
            let mut handles = vec![];
            let chunk = paths.len().div_ceil(workers);
            for (g, group) in paths.chunks(chunk).enumerate() {
                handles.push(scope.spawn(move || {
                    group
                        .iter()
                        .enumerate()
                        .map(|(i, path)| {
                            let mut w = s.world.clone();
                            for (k, u) in path.iter().enumerate() {
                                w.advance_drive(
                                    u,
                                    efforts.map(|e| e[g * chunk + i][k].as_slice()),
                                    1,
                                )?;
                            }
                            Ok(w)
                        })
                        .collect::<Result<Vec<_>, &'static str>>()
                }));
            }
            let mut out = Vec::with_capacity(paths.len());
            for h in handles {
                out.extend(h.join().map_err(|_| "branch worker panic")??);
            }
            Ok(out)
        })
    }
}
