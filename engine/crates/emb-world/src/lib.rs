use emb_agent::{Command, Observation};
use emb_core::{Tick, WorldId};
use emb_physics::MujocoSim;
pub use emb_physics::{MujocoRuntime, Snapshot};
pub struct World<'a> {
    pub id: WorldId,
    sim: MujocoSim<'a>,
    tick: Tick,
    epoch: u64,
    paused: bool,
}
impl<'a> World<'a> {
    pub fn load(rt: &'a MujocoRuntime, path: &str, dt: f64) -> Result<Self, String> {
        let sim = rt.load_xml(path)?;
        if sim.timestep() != dt {
            return Err(format!("model timestep is {}", sim.timestep()));
        }
        Ok(Self {
            id: WorldId::allocate(),
            sim,
            tick: 0,
            epoch: 0,
            paused: false,
        })
    }
    pub fn apply(&mut self, c: Command) -> Result<(Observation, Option<Snapshot>), String> {
        let mut snap = None;
        match c {
            Command::Read => (),
            Command::Save => snap = Some(self.sim.snapshot()),
            Command::Pause => self.paused = true,
            Command::Resume => self.paused = false,
            Command::Restore(t, s) => {
                self.sim.restore(&s)?;
                self.tick = t;
                self.epoch += 1;
            }
            Command::Advance(a, n) => {
                if self.paused
                    || a.epoch != self.epoch
                    || n == 0
                    || n > 1000
                    || self.tick.saturating_add(n as u64 - 1) > a.until
                {
                    return Err("invalid advance".into());
                }
                self.sim.set_ctrl(&a.ctrl)?;
                for _ in 0..n {
                    self.sim.step();
                    self.tick += 1;
                }
            }
            Command::Step(a) => {
                if self.paused || a.epoch != self.epoch || a.until < self.tick {
                    return Err("paused or stale action".into());
                }
                self.sim.set_ctrl(&a.ctrl)?;
                self.sim.step();
                self.tick += 1;
            }
            Command::Close => return Err("closed".into()),
        }
        Ok((
            Observation {
                tick: self.tick,
                epoch: self.epoch,
                time: self.sim.time(),
                qpos: self.sim.qpos(),
                qvel: self.sim.qvel(),
            },
            snap,
        ))
    }
}
pub mod graph;
