use super::*;
use emb_agent::tracking::{Controller, Task};
use emb_cuda::learner::ResultRow;
#[path = "training.rs"]
mod training;
pub use training::CudaPpo;
macro_rules! rollout {
    ($batch:ty) => {
        impl $batch {
            pub(crate) fn actor(
                &mut self,
                c: Controller<'_>,
                task: &Task,
                audit: bool,
            ) -> ResultD<ResultRow> {
                self.gpu.get_mut().map_err(|_| "GPU lock")?.actor(
                    c,
                    task,
                    self.n,
                    self.dt,
                    &mut self.state,
                    &mut self.tick,
                    audit,
                )
            }
        }
    };
}
rollout!(CudaBatch);
rollout!(CudaContacts);

macro_rules! learner {
    ($batch:ty) => {
        impl $batch {
            pub(crate) fn learn(
                &mut self,
                trainer: &mut emb_agent::ppo::Ppo,
                lr: f64,
            ) -> ResultD<[f64; 4]> {
                self.gpu
                    .get_mut()
                    .map_err(|_| "GPU lock")?
                    .learn(trainer, lr)
            }
        }
    };
}
learner!(CudaBatch);
learner!(CudaContacts);
