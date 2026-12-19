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
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    pub fn pause(&mut self, value: bool) {
        self.paused = value;
    }
    pub fn step(&mut self, action: &[f64], epoch: u64, until: u64) -> Result<(), &'static str> {
        if self.paused || epoch != self.epoch || until < self.world.state.tick {
            return Err("paused or stale action");
        }
        self.world.advance(action, 1)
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
        self.check(s)?;
        let steps = paths.first().map_or(0, Vec::len);
        if !(1..=64).contains(&paths.len())
            || !(1..=100000).contains(&steps)
            || paths.iter().any(|p| p.len() != steps)
        {
            return Err("invalid branch count or horizon");
        }
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(16);
        std::thread::scope(|scope| {
            let mut handles = vec![];
            for group in paths.chunks(paths.len().div_ceil(workers)) {
                handles.push(scope.spawn(move || {
                    group
                        .iter()
                        .map(|path| {
                            let mut w = s.world.clone();
                            for u in path {
                                w.advance(u, 1)?;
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
