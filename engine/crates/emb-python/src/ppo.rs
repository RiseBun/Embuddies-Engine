use emb_agent::ppo::{Policy, Ppo};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

#[pyclass]
pub struct RustPpo(Ppo);
#[pymethods]
impl RustPpo {
    #[new]
    fn new(dof: usize, worlds: usize, horizon: usize, seed: u64) -> PyResult<Self> {
        Ppo::new(dof, worlds, horizon, seed)
            .map(Self)
            .map_err(PyValueError::new_err)
    }
    fn act(&mut self, py: Python<'_>, x: Vec<f64>, std: f64) -> PyResult<Vec<f64>> {
        py.allow_threads(|| self.0.act(&x, std))
            .map_err(PyValueError::new_err)
    }
    fn reward(&mut self, r: Vec<f64>) -> PyResult<()> {
        self.0.reward(&r).map_err(PyValueError::new_err)
    }
    fn update(&mut self, py: Python<'_>, lr: f64) -> PyResult<[f64; 4]> {
        py.allow_threads(|| self.0.update(lr))
            .map_err(PyValueError::new_err)
    }
    fn update_cuda(
        &mut self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        lr: f64,
    ) -> PyResult<[f64; 4]> {
        let p = &mut self.0;
        macro_rules! dispatch {
            ($ty:ty) => {
                if batch.is_instance_of::<$ty>() {
                    let mut batch = batch.extract::<PyRefMut<'_, $ty>>()?;
                    let x = &mut *batch;
                    return py
                        .allow_threads(|| x.learn(p, lr))
                        .map_err(PyValueError::new_err);
                }
            };
        }
        dispatch!(crate::cuda::CudaBatch);
        dispatch!(crate::cuda::CudaContacts);
        Err(PyValueError::new_err(
            "expected CUDA joint or contact batch",
        ))
    }
    fn critic_weights(&self) -> Vec<f64> {
        self.0.critic_weights().to_vec()
    }
    fn checkpoint<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.policy().encode())
    }
}
#[pyclass]
pub struct RustPolicy(Policy);
#[pymethods]
impl RustPolicy {
    #[new]
    fn new(data: &[u8]) -> PyResult<Self> {
        Policy::decode(data)
            .map(Self)
            .map_err(PyValueError::new_err)
    }
    #[getter]
    fn dof(&self) -> usize {
        self.0.dof()
    }
    fn predict(&self, py: Python<'_>, x: Vec<f64>) -> PyResult<Vec<f64>> {
        py.allow_threads(|| self.0.predict(&x))
            .map_err(PyValueError::new_err)
    }
}

use emb_agent::tracking::{Batch, Task};
type Report = (f64, Vec<u8>, Vec<f64>);
#[pyfunction]
#[pyo3(signature = (batch, controller, center, scale, goals, steps, horizon, std, drive=None,compact=true))]
#[allow(clippy::too_many_arguments)]
pub fn tracking_rollout(
    py: Python<'_>,
    batch: &Bound<'_, PyAny>,
    controller: &Bound<'_, PyAny>,
    center: Vec<f64>,
    scale: Vec<f64>,
    goals: Vec<f32>,
    steps: usize,
    horizon: usize,
    std: f64,
    drive: Option<(Vec<f64>, Vec<f64>)>,
    compact: bool,
) -> PyResult<Report> {
    let task = Task {
        center,
        scale,
        goals,
        steps,
        horizon,
        drive,
    };
    let run = |b: &mut dyn Batch| -> PyResult<Report> {
        let result = if controller.is_instance_of::<RustPpo>() {
            let mut trainer = controller.extract::<PyRefMut<'_, RustPpo>>()?;
            let p = &mut trainer.0;
            py.allow_threads(|| p.rollout(&task, b, std))
        } else {
            let policy = controller.extract::<PyRef<'_, RustPolicy>>()?;
            let p = &policy.0;
            py.allow_threads(|| task.evaluate(b, p))
        }
        .map_err(PyValueError::new_err)?;
        Ok((result.mean_reward, result.tail, result.positions))
    };
    macro_rules! dispatch {
        ($ty:ty) => {
            if batch.is_instance_of::<$ty>() {
                return run(&mut *batch.extract::<PyRefMut<'_, $ty>>()?);
            }
        };
    }
    dispatch!(crate::articulations::Articulations);
    dispatch!(crate::articulations::ContactBatch);
    dispatch!(crate::cuda::CudaBatch);
    if batch.is_instance_of::<crate::cuda::CudaContacts>() {
        let mut b = batch.extract::<PyRefMut<'_, crate::cuda::CudaContacts>>()?;
        if compact {
            return b.compact(horizon, run);
        }
        let result = run(&mut *b)?;
        b.note_full(horizon);
        return Ok(result);
    }
    Err(PyValueError::new_err("unsupported tracking batch"))
}

type GpuReport = (f64, Vec<u8>, Vec<f64>, usize, usize, Vec<f64>);
#[pyfunction]
#[pyo3(signature = (batch,controller,center,scale,goals,steps,horizon,std,drive=None,audit=false))]
#[allow(clippy::too_many_arguments)]
pub fn actor_rollout(
    py: Python<'_>,
    batch: &Bound<'_, PyAny>,
    controller: &Bound<'_, PyAny>,
    center: Vec<f64>,
    scale: Vec<f64>,
    goals: Vec<f32>,
    steps: usize,
    horizon: usize,
    std: f64,
    drive: Option<(Vec<f64>, Vec<f64>)>,
    audit: bool,
) -> PyResult<GpuReport> {
    use emb_agent::tracking::Controller;
    let task = Task {
        center,
        scale,
        goals,
        steps,
        horizon,
        drive,
    };
    let mut trainer;
    let policy;
    let c = if controller.is_instance_of::<RustPpo>() {
        trainer = controller.extract::<PyRefMut<'_, RustPpo>>()?;
        Controller::Train(&mut trainer.0, std)
    } else {
        policy = controller.extract::<PyRef<'_, RustPolicy>>()?;
        Controller::Eval(&policy.0)
    };
    macro_rules! run {
        ($ty:ty) => {{
            let mut data = batch.extract::<PyRefMut<'_, $ty>>()?;
            let b = &mut *data;
            py.allow_threads(|| b.actor(c, &task, audit))
        }};
    }
    let r = if batch.is_instance_of::<crate::cuda::CudaBatch>() {
        run!(crate::cuda::CudaBatch)
    } else {
        run!(crate::cuda::CudaContacts)
    }
    .map_err(PyValueError::new_err)?;
    Ok((
        r.summary.mean_reward,
        r.summary.tail,
        r.summary.positions,
        r.upload,
        r.download,
        r.history,
    ))
}
