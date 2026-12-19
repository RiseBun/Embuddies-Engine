pub mod metrics;
use emb_core::Tick;
#[derive(Clone, Debug)]
pub struct Observation {
    pub tick: Tick,
    pub epoch: u64,
    pub time: f64,
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
}
#[derive(Clone, Debug)]
pub struct Action {
    pub epoch: u64,
    pub until: Tick,
    pub ctrl: Vec<f64>,
}
#[derive(Clone, Debug)]
pub enum Command {
    Read,
    Step(Action),
    Advance(Action, u32),
    Pause,
    Resume,
    Restore(Tick, emb_physics::Snapshot),
    Save,
    Close,
}
