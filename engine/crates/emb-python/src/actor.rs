//! Immutable starting state + two rotating device candidates. The simulator
//! and PPO sampler commit only after validating the entire trajectory.
use super::*;
use emb_agent::ppo::DeviceRollout;
use emb_agent::tracking::{Controller, Summary, Task};
const SPARE: usize = 6;
const PARAMS: usize = 7;
const HISTORY: usize = 8;
const TEMP: usize = 9;
const UPDATE: usize = 10;
#[path = "training.rs"]
mod training;
pub use training::CudaPpo;

pub(crate) struct ResultRow {
    pub summary: Summary,
    pub history: Vec<f64>,
    pub upload: usize,
    pub download: usize,
}
impl Device {
    fn reserve_actor(&mut self, slot: usize, size: usize) -> ResultD<()> {
        let capacity = &mut self.actor_capacity[slot - PARAMS];
        if *capacity >= size {
            return Ok(());
        }
        let old = self.buffers[slot];
        unsafe {
            if old != 0 {
                self.api
                    .check((self.api.cuMemFree_v2)(old), "free actor allocation")?;
                self.buffers[slot] = 0;
                *capacity = 0;
            }
            let mut p = 0;
            self.api.check(
                (self.api.cuMemAlloc_v2)(&mut p, size),
                "allocate actor buffers",
            )?;
            self.buffers[slot] = p;
            *capacity = size;
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn actor(
        &mut self,
        c: Controller<'_>,
        task: &Task,
        d: usize,
        dt: f64,
        state: &mut Vec<f64>,
        tick: &mut u64,
        audit: bool,
    ) -> ResultD<ResultRow> {
        if d == 0 {
            return Err("CUDA actor requires actuated joints".into());
        }
        let stride = if self.stride == 0 {
            2 * d
        } else {
            self.stride as usize
        };
        let n = state.len() / stride;
        let pending = DeviceRollout::prepare(c, task, n, d)?;
        let next_tick = tick
            .checked_add((task.horizon * task.steps) as u64)
            .ok_or("tick overflow")?;
        let upload = std::mem::size_of_val(pending.params());
        let reduce = pending.std() == 0. && !audit;
        let mut history: Vec<f64> = vec![
            0.;
            if reduce {
                n * (6 + d)
            } else {
                pending.history_len()
            }
        ];
        let mut end = vec![0.; state.len()];
        let download = (history.len() + end.len()) * 8;
        let _guard = self.enter()?;
        let api = self.api.clone();
        self.reserve_sampling(
            upload,
            pending.history_len() * 8,
            n * 256 * 8,
            state.len() * 8,
        )?;
        unsafe {
            api.check(
                (api.cuMemcpyHtoD_v2)(
                    self.buffers[PARAMS],
                    pending.params().as_ptr().cast(),
                    upload,
                ),
                "upload policy and task",
            )?;
        }
        // Keep slot 1 immutable during sampling. The local slots are restored on
        // any driver or validation failure, including a failed final download.
        let initial = self.buffers;
        let result = (|| -> ResultD<Summary> {
            self.sample(n, d, stride, task, pending.std(), dt, reduce)?;
            unsafe {
                api.check(
                    (api.cuMemcpyDtoH_v2)(
                        history.as_mut_ptr().cast(),
                        self.buffers[if reduce { TEMP } else { HISTORY }],
                        history.len() * 8,
                    ),
                    "download rollout",
                )?;
                api.check(
                    (api.cuMemcpyDtoH_v2)(end.as_mut_ptr().cast(), self.buffers[1], end.len() * 8),
                    "download final state",
                )?;
            }
            if end.iter().any(|x: &f64| !x.is_finite()) {
                return Err("CUDA physics overflow or instability".into());
            }
            if reduce {
                if history.iter().any(|x| !x.is_finite()) {
                    return Err("invalid CUDA evaluation or physics overflow".into());
                }
                Ok(Summary {
                    mean_reward: history[..n].iter().sum::<f64>() / (n * task.horizon) as f64,
                    tail: history[n..6 * n].iter().map(|&x| x as u8).collect(),
                    positions: history[6 * n..].to_vec(),
                })
            } else {
                pending.finish(&history).map_err(String::from)
            }
        })();
        let summary = match result {
            Ok(s) => s,
            Err(e) => {
                self.buffers = initial;
                return Err(e);
            }
        };
        *state = end;
        *tick = next_tick;
        Ok(ResultRow {
            summary,
            history: if audit { history } else { vec![] },
            upload,
            download,
        })
    }
}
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

impl Device {
    fn learn(&mut self, trainer: &mut emb_agent::ppo::Ppo, lr: f64) -> ResultD<[f64; 4]> {
        let _guard = self.enter()?;
        trainer.update_device(lr, |data, output, n, lanes, d, std, step| {
            self.launch_update(data, output, n, lanes, d, std, step, lr)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_update(
        &mut self,
        data: &mut [f64],
        output: usize,
        n: usize,
        lanes: usize,
        d: usize,
        std: f64,
        step: i32,
        lr: f64,
    ) -> ResultD<()> {
        self.reserve_update(output, n, lanes, d)?;
        let ptr = self.buffers[UPDATE];
        let api = self.api.clone();
        unsafe {
            api.check(
                (api.cuMemcpyHtoD_v2)(ptr, data.as_ptr().cast(), std::mem::size_of_val(data)),
                "upload optimizer",
            )?;
            self.dispatch_update(n, lanes, d, std, step, lr)?;
            api.check(
                (api.cuMemcpyDtoH_v2)(data.as_mut_ptr().cast(), ptr, output * 8),
                "download optimizer",
            )
        }
    }

    fn reserve_update(&mut self, output: usize, n: usize, lanes: usize, d: usize) -> ResultD<()> {
        let count = (output - 4) / 3;
        let batch = 256.max(2 * lanes).min(n);
        let words = output + n * (4 * d + 7) + 2 * n + 258 + batch * (4 * d + 517) + count * 17;
        self.reserve_actor(UPDATE, words * 8)
    }
    fn dispatch_update(
        &self,
        n: usize,
        lanes: usize,
        d: usize,
        std: f64,
        mut step: i32,
        lr: f64,
    ) -> ResultD<()> {
        let count = 2 * ((3 * d + 1) * 64 + 65 * 64) + 65 * (d + 1);
        let batch = 256.max(2 * lanes).min(n);
        let api = &self.api;
        let ptr = self.buffers[UPDATE];
        let mut kernel = null_mut();
        unsafe {
            api.check(
                (api.cuModuleGetFunction)(&mut kernel, self.module, c"ppo_step".as_ptr()),
                "load PPO",
            )?;
            let (samples, worlds, dof) = (n as u32, lanes as u32, d as u32);
            let launch = |phase: u32,
                          threads: usize,
                          offset: u32,
                          size: u32,
                          bc1: f64,
                          bc2: f64| {
                macro_rules! args {($($v:expr),*)=>{[ $(std::ptr::addr_of!($v).cast_mut().cast::<c_void>()),* ]}}
                let mut args =
                    args![ptr, samples, worlds, dof, offset, size, phase, lr, std, bc1, bc2];
                api.check(
                    (api.cuLaunchKernel)(
                        kernel,
                        threads.div_ceil(128) as u32,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        null_mut(),
                        args.as_mut_ptr(),
                        null_mut(),
                    ),
                    "launch PPO",
                )
            };
            for (phase, threads) in [lanes, 256, 1, 256, 1].into_iter().enumerate() {
                launch(phase as u32, threads, 0, 0, 0., 0.)?;
            }
            for epoch in 0..4 {
                for first in (0..n).step_by(batch) {
                    let m = batch.min(n - first);
                    step += 1;
                    let (bc1, bc2) = (1. - 0.9f64.powi(step), 1. - 0.999f64.powi(step));
                    for (phase, threads) in [
                        128 * m,
                        128 * m,
                        m,
                        128 * m,
                        128 * m,
                        count * 16,
                        256,
                        1,
                        count,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        launch(
                            5 + phase as u32,
                            threads,
                            (epoch * n + first) as u32,
                            m as u32,
                            bc1,
                            bc2,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
    fn reserve_sampling(
        &mut self,
        params: usize,
        history: usize,
        scratch: usize,
        frame: usize,
    ) -> ResultD<()> {
        let api = self.api.clone();
        unsafe {
            if self.actor_fn.is_null() {
                let mut handle = null_mut();
                api.check(
                    (api.cuModuleGetFunction)(&mut handle, self.module, c"actor_step".as_ptr()),
                    "resolve actor kernel",
                )?;
                self.actor_fn = handle;
            }
            if self.buffers[SPARE] == 0 {
                let mut p = 0;
                api.check((api.cuMemAlloc_v2)(&mut p, frame), "reserve rollout frame")?;
                self.buffers[SPARE] = p;
            }
            self.reserve_actor(PARAMS, params)?;
            self.reserve_actor(HISTORY, history)?;
            self.reserve_actor(TEMP, scratch)?;
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn sample(
        &mut self,
        n: usize,
        d: usize,
        stride: usize,
        task: &Task,
        std: f64,
        dt: f64,
        reduce: bool,
    ) -> ResultD<()> {
        let api = self.api.clone();
        let count = n as u32;
        let dof = d as u32;
        let width = stride as u32;
        let horizon = task.horizon as u32;

        macro_rules! args {($($v:expr),*)=>{[ $(std::ptr::addr_of!($v).cast_mut().cast::<c_void>()),* ]}}
        unsafe {
            for t in 0..=horizon {
                let a = &self.buffers;
                for phase in 0u32..if t < horizon { 4 } else { 1 } {
                    let phase = if reduce && t == horizon { 4 } else { phase };
                    let hidden = phase == 1 || phase == 2;
                    let threads = if hidden && std == 0. { 64 } else { 128 };
                    let blocks = if hidden { count } else { count.div_ceil(128) };
                    let mut params = args![
                        a[1], a[3], a[PARAMS], a[HISTORY], a[TEMP], count, dof, width, t, std,
                        phase
                    ];
                    api.check(
                        (api.cuLaunchKernel)(
                            self.actor_fn,
                            blocks,
                            1,
                            1,
                            threads,
                            1,
                            1,
                            0,
                            null_mut(),
                            params.as_mut_ptr(),
                            null_mut(),
                        ),
                        "launch actor",
                    )?;
                }
                if t < horizon {
                    self.launch_candidate(count, dof, task.steps as u32, dt)?;
                    self.buffers.swap(1, 2);
                    if t == 0 {
                        self.buffers.swap(2, SPARE);
                    }
                }
            }
        }
        Ok(())
    }
}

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
