//! Immutable starting state + two rotating device candidates. The simulator
//! and PPO sampler commit only after validating the entire trajectory.
use super::*;
use emb_agent::ppo::DeviceRollout;
use emb_agent::tracking::{Controller, Summary, Task};
const SPARE: usize = 6;
const PARAMS: usize = 7;
const HISTORY: usize = 8;
const TEMP: usize = 9;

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
                api.check(
                    (api.cuMemAlloc_v2)(&mut p, state.len() * 8),
                    "reserve rollout frame",
                )?;
                self.buffers[SPARE] = p;
            }
            self.reserve_actor(PARAMS, upload)?;
            self.reserve_actor(HISTORY, pending.history_len() * 8)?;
            self.reserve_actor(TEMP, n * 256 * 8)?;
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
            let count = n as u32;
            let dof = d as u32;
            let width = stride as u32;
            let horizon = task.horizon as u32;
            let std = pending.std();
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
