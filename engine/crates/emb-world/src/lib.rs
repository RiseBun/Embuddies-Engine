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
        let sample = matches!(&c, Command::Sample(_, _));
        let mut totals = std::collections::BTreeMap::new();
        let mut steps = 1;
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
            Command::Keyframe(index) => {
                self.sim.keyframe(index)?;
                self.epoch += 1;
                self.tick = 0;
            }
            Command::Advance(a, n) | Command::Sample(a, n) => {
                if self.paused
                    || a.epoch != self.epoch
                    || n == 0
                    || n > 1000
                    || self.tick.saturating_add(n as u64 - 1) > a.until
                {
                    return Err("invalid advance".into());
                }
                steps = n;
                if sample
                    && a.ctrl
                        .iter()
                        .zip(self.sim.ctrl_limits())
                        .any(|(u, b)| *u < b[0] || *u > b[1])
                {
                    return Err("sampled control out of range".into());
                }
                self.sim.set_ctrl(&a.ctrl)?;
                for _ in 0..n {
                    self.sim.step();
                    self.tick += 1;
                    if sample {
                        self.sim.accumulate_normal(&mut totals)?;
                    }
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
                contacts: totals
                    .into_iter()
                    .map(|((i, j), f)| (i, j, f / steps as f64))
                    .collect(),
            },
            snap,
        ))
    }
}
pub mod graph;
