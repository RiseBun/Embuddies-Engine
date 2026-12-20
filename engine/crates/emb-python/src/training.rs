//! One resident learner per training batch. Resetting the simulation leaves
//! learned state intact. A second live learner cannot alias its storage.
use super::*;
use emb_agent::ppo::Schedule;
use emb_agent::tracking::Task;
use pyo3::types::PyBytes;

const BANK: usize = 11;

#[pyclass]
pub struct CudaPpo {
    batch: Py<PyAny>,
    _lease: Arc<()>,
    plan: Schedule,
    output: usize,
    active: usize,
}

type TrainReport = (f64, Vec<u8>, Vec<f64>, [f64; 4], usize, usize);
macro_rules! with_batch {
    ($batch:expr,$b:ident,$body:expr) => {{
        if $batch.is_instance_of::<CudaBatch>() {
            let mut object = $batch.extract::<PyRefMut<'_, CudaBatch>>()?;
            let $b = &mut *object;
            $body
        } else {
            let mut object = $batch.extract::<PyRefMut<'_, CudaContacts>>()?;
            let $b = &mut *object;
            $body
        }
    }};
}

#[pymethods]
impl CudaPpo {
    #[new]
    fn new(py: Python<'_>, batch: &Bound<'_, PyAny>, horizon: usize, seed: u64) -> PyResult<Self> {
        let lease = Arc::new(());
        let (plan, output) = with_batch!(batch, b, {
            let d = b.n;
            let gpu = b
                .gpu
                .get_mut()
                .map_err(|_| PyRuntimeError::new_err("GPU lock"))?;
            let stride = if gpu.stride == 0 {
                2 * d
            } else {
                gpu.stride as usize
            };
            if stride == 0 || d == 0 {
                return Err(PyValueError::new_err("PPO requires actuated joints"));
            }
            let n = b.state.len() / stride;
            let (plan, init) = Schedule::new(d, n, horizon, seed).map_err(PyValueError::new_err)?;
            py.allow_threads(|| gpu.bind_learner(&lease, &init))
                .map_err(PyValueError::new_err)?;
            (plan, init.len())
        });
        Ok(Self {
            batch: batch.clone().unbind(),
            _lease: lease,
            plan,
            output,
            active: 0,
        })
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(center,scale,goals,steps,std,lr,drive=None,*,isolated=false))]
    fn train(
        &mut self,
        py: Python<'_>,
        center: Vec<f64>,
        scale: Vec<f64>,
        goals: Vec<f32>,
        steps: usize,
        std: f64,
        lr: f64,
        drive: Option<(Vec<f64>, Vec<f64>)>,
        isolated: bool,
    ) -> PyResult<TrainReport> {
        let task = Task {
            center,
            scale,
            goals,
            steps,
            horizon: self.plan.horizon,
            drive,
        };
        let batch = self.batch.bind(py);
        let (plan, active, output) = (&mut self.plan, &mut self.active, self.output);
        with_batch!(batch, b, {
            let gpu = b
                .gpu
                .get_mut()
                .map_err(|_| PyRuntimeError::new_err("GPU lock"))?;
            let (state, tick, dt) = (&mut b.state, &mut b.tick, b.dt);
            py.allow_threads(|| {
                gpu.round(
                    plan, active, output, &task, std, lr, dt, state, tick, isolated,
                )
            })
            .map_err(PyValueError::new_err)
        })
    }
    fn checkpoint<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let batch = self.batch.bind(py);
        let d = self.plan.dof;
        let mut data = vec![0f64; (3 * d + 1) * 64 + 65 * (64 + d)];
        with_batch!(batch, b, {
            let gpu = b
                .gpu
                .get_mut()
                .map_err(|_| PyRuntimeError::new_err("GPU lock"))?;
            let _guard = gpu.enter().map_err(PyRuntimeError::new_err)?;
            unsafe {
                gpu.api
                    .check(
                        (gpu.api.cuMemcpyDtoH_v2)(
                            data.as_mut_ptr().cast(),
                            gpu.buffers[BANK] + ((self.active * self.output + 4) * 8) as u64,
                            data.len() * 8,
                        ),
                        "export policy",
                    )
                    .map_err(PyRuntimeError::new_err)?;
            }
        });
        let mut raw = b"EMBPPO01".to_vec();
        raw.push(d as u8);
        for w in data {
            raw.extend(w.to_le_bytes());
        }
        Ok(PyBytes::new(py, &raw))
    }
}

impl Device {
    fn bind_learner(&mut self, lease: &Arc<()>, init: &[f64]) -> ResultD<()> {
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
    fn round(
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
            self.sample(l, d, state.len() / l, task, std, dt, true)?;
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
