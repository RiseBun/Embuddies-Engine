//! Immutable starting state + two rotating device candidates. The simulator
//! and PPO sampler commit only after validating the entire trajectory.
use crate::{
    physics::{ContactBatch, RawDevice},
    Pointer, ResultD,
};
use emb_agent::ppo::Schedule;
use std::{ffi::c_void, ptr::null_mut, sync::Arc};
const BANK: usize = 11;
pub type TrainReport = (f64, Vec<u8>, Vec<f64>, [f64; 4], usize, usize);
use emb_agent::ppo::DeviceRollout;
use emb_agent::tracking::{Controller, Summary, Task};
const SPARE: usize = 6;
const PARAMS: usize = 7;
const HISTORY: usize = 8;
const TEMP: usize = 9;
const UPDATE: usize = 10;
pub struct ResultRow {
    pub summary: Summary,
    pub history: Vec<f64>,
    pub upload: usize,
    pub download: usize,
}
impl RawDevice {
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
    pub fn actor(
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
            self.sample(
                n,
                d,
                stride,
                task,
                pending.std(),
                dt,
                reduce,
                pending.residual,
            )?;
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
impl RawDevice {
    pub fn learn(&mut self, trainer: &mut emb_agent::ppo::Ppo, lr: f64) -> ResultD<[f64; 4]> {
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
        residual: bool,
    ) -> ResultD<()> {
        let residual = residual as u32;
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
                        phase, residual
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

impl RawDevice {
    pub fn bind_learner(&mut self, lease: &Arc<()>, init: &[f64]) -> ResultD<()> {
        if self.learner.upgrade().is_some() {
            return Err("batch already owns a live CUDA trainer".into());
        }
        let _guard = self.enter()?;
        let bytes = std::mem::size_of_val(init);
        self.reserve_actor(BANK, 2 * bytes)?;
        unsafe {
            self.api.check(
                (self.api.cuMemcpyHtoD_v2)(self.buffers[BANK], init.as_ptr().cast(), bytes),
                "initialize PPO bank",
            )?;
        }
        self.learner = Arc::downgrade(lease);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn round(
        &mut self,
        plan: &mut Schedule,
        active: &mut usize,
        output: usize,
        task: &Task,
        std: f64,
        lr: f64,
        dt: f64,
        state: &mut Vec<f64>,
        tick: &mut u64,
        isolated: bool,
    ) -> ResultD<TrainReport> {
        let (l, d, h) = (plan.worlds, plan.dof, plan.horizon);
        task.validate(l, d)?;
        if !(1e-4..=10.).contains(&std) || !(1e-8..=0.1).contains(&lr) {
            return Err("invalid noise or learning rate".into());
        }
        let next_tick = tick
            .checked_add((h * task.steps) as u64)
            .ok_or("tick overflow")?;
        let mut next = plan.clone();
        let (seed, indices) = next.advance()?;
        let n = l * h;
        let count = (output - 4) / 3;
        let mut goals = Vec::with_capacity(2 * d + 3 * l * d);
        goals.extend_from_slice(&task.center);
        goals.extend_from_slice(&task.scale);
        goals.extend(task.goals.iter().map(|&x| x as f64));
        if let Some((gain, bias)) = &task.drive {
            goals.extend_from_slice(gain);
            goals.extend_from_slice(bias);
        } else {
            goals.resize(goals.len() + l * d, 1.);
            goals.resize(goals.len() + l * d, 0.);
        }
        let summary = l * (6 + d);
        let mut result = vec![0f64; summary + 260];
        let mut end = vec![0f64; if isolated { 0 } else { state.len() }];
        let _guard = self.enter()?;
        self.reserve_sampling(
            (count + goals.len() + n * d) * 8,
            (h + 1) * l * (5 * d + 3) * 8,
            (l * 256).max(result.len()) * 8,
            state.len() * 8,
        )?;
        self.reserve_update(output, n, l, d)?;
        let api = self.api.clone();
        let a = self.buffers;
        let start = a[BANK] + (*active * output * 8) as u64;
        let dest = a[BANK] + ((1 - *active) * output * 8) as u64;
        let mut kernel = null_mut();
        let input = output + n * (4 * d + 7);
        unsafe {
            api.check(
                (api.cuModuleGetFunction)(&mut kernel, self.module, c"ppo_bridge".as_ptr()),
                "load PPO bridge",
            )?;
            api.check(
                (api.cuMemcpyHtoD_v2)(
                    a[PARAMS] + (count * 8) as u64,
                    goals.as_ptr().cast(),
                    goals.len() * 8,
                ),
                "upload goals",
            )?;
            // Reuse both advantage and return arrays until GAE starts.
            api.check(
                (api.cuMemcpyHtoD_v2)(
                    a[UPDATE] + (input * 8) as u64,
                    indices.as_ptr().cast(),
                    indices.len() * 4,
                ),
                "upload sample order",
            )?;
        }
        let bridge = |phase: u32, threads: usize, bank: Pointer| {
            let (samples, worlds, dof) = (n as u32, l as u32, d as u32);
            macro_rules! args {($($v:expr),*)=>{[ $(std::ptr::addr_of!($v).cast_mut().cast::<c_void>()),* ]}}
            let mut params = args![
                bank, a[PARAMS], a[HISTORY], a[UPDATE], a[TEMP], samples, worlds, dof, std, seed,
                phase
            ];
            unsafe {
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
                        params.as_mut_ptr(),
                        null_mut(),
                    ),
                    "launch PPO bridge",
                )
            }
        };
        let transaction = (|| -> ResultD<()> {
            bridge(0, output, start)?;
            bridge(1, n * d, start)?;
            self.sample(l, d, state.len() / l, task, std, dt, true, plan.residual)?;
            bridge(2, n, start)?;
            self.dispatch_update(n, l, d, std, plan.step, lr)?;
            bridge(3, 256, dest)?;
            unsafe {
                api.check(
                    (api.cuMemcpyDtoH_v2)(result.as_mut_ptr().cast(), a[TEMP], result.len() * 8),
                    "read training summary",
                )?;
                if !isolated {
                    api.check(
                        (api.cuMemcpyDtoH_v2)(
                            end.as_mut_ptr().cast(),
                            self.buffers[1],
                            end.len() * 8,
                        ),
                        "read physics state",
                    )?;
                }
            }
            if result.iter().chain(&end).any(|x| !x.is_finite()) {
                return Err("resident PPO overflow in physics or learning".into());
            }
            Ok(())
        })();
        if let Err(e) = transaction {
            self.buffers = a;
            return Err(e);
        }
        *active = 1 - *active;
        *plan = next;
        let download = (result.len() + end.len()) * 8;
        if isolated {
            // sample() keeps the original GPU frame immutable. Restore slot
            // identities without touching either mirror of the initial state.
            self.buffers = a;
        } else {
            *tick = next_tick;
            *state = end;
        }
        Ok((
            result[..l].iter().sum::<f64>() / n as f64,
            result[l..6 * l].iter().map(|&x| x as u8).collect(),
            result[6 * l..summary].to_vec(),
            std::array::from_fn(|i| result[summary + i]),
            goals.len() * 8 + indices.len() * 4,
            download,
        ))
    }
}

impl RawDevice {
    pub fn checkpoint(&self, d: usize, active: usize, output: usize) -> ResultD<Vec<u8>> {
        if !(1..=64).contains(&d) || active > 1 || self.learner.upgrade().is_none() {
            return Err("invalid checkpoint".into());
        }
        let mut data = vec![0f64; (3 * d + 1) * 64 + 65 * (64 + d)];
        let offset = active
            .checked_mul(output)
            .and_then(|n| n.checked_add(4))
            .ok_or("checkpoint overflow")?;
        if offset
            .checked_add(data.len())
            .ok_or("invalid checkpoint length")?
            > self.actor_capacity[BANK - PARAMS] / 8
        {
            return Err("checkpoint outside bank".into());
        }
        let _guard = self.enter()?;
        unsafe {
            self.api.check(
                (self.api.cuMemcpyDtoH_v2)(
                    data.as_mut_ptr().cast(),
                    self.buffers[BANK] + (offset * 8) as u64,
                    data.len() * 8,
                ),
                "export policy",
            )?;
        }
        let mut raw = b"EMBPPO01".to_vec();
        raw.push(d as u8);
        for w in data {
            raw.extend(w.to_le_bytes());
        }
        emb_agent::ppo::Policy::decode(&raw)?;
        Ok(raw)
    }
}

/// The initial world records are restored on-device after each round.
/// No optimizer tensors or trajectory histories pass through host memory.
pub struct ResidentPpo {
    batch: ContactBatch,
    plan: Schedule,
    _lease: Arc<()>,
    output: usize,
    active: usize,
}
impl ResidentPpo {
    pub fn new(batch: ContactBatch, horizon: usize, seed: u64) -> ResultD<Self> {
        Self::tracking(batch, horizon, seed, false)
    }
    pub fn tracking(
        mut batch: ContactBatch,
        horizon: usize,
        seed: u64,
        residual: bool,
    ) -> ResultD<Self> {
        if batch.elapsed() != 0 {
            return Err("expected a fresh CUDA batch".into());
        }
        let (n, d) = batch.shape();
        let (plan, init) = Schedule::tracking(d, n, horizon, seed, residual)?;
        let lease = Arc::new(());
        batch.device.bind_learner(&lease, &init)?;
        Ok(Self {
            batch,
            plan,
            _lease: lease,
            output: init.len(),
            active: 0,
        })
    }
    pub fn name(&self) -> &str {
        self.batch.name()
    }
    pub fn train(&mut self, task: &Task, std: f64, lr: f64) -> ResultD<TrainReport> {
        if task.horizon != self.plan.horizon {
            return Err("PPO horizon changed".into());
        }
        self.batch.device.round(
            &mut self.plan,
            &mut self.active,
            self.output,
            task,
            std,
            lr,
            self.batch.dt,
            &mut self.batch.home,
            &mut 0,
            true,
        )
    }
    pub fn checkpoint(&self) -> ResultD<Vec<u8>> {
        let raw = self
            .batch
            .device
            .checkpoint(self.plan.dof, self.active, self.output)?;
        Ok(emb_agent::ppo::Policy::decode(&raw)?
            .with_residual(self.plan.residual)
            .encode())
    }
}
