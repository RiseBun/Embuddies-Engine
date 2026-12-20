//! One resident learner per training batch. Resetting the simulation leaves
//! learned state intact. A second live learner cannot alias its storage.
use super::*;
use emb_agent::ppo::Schedule;
use emb_agent::tracking::Task;
use pyo3::types::PyBytes;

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
        let raw = with_batch!(batch, b, {
            b.gpu
                .get_mut()
                .map_err(|_| PyRuntimeError::new_err("GPU lock"))?
                .checkpoint(d, self.active, self.output)
                .map_err(PyRuntimeError::new_err)?
        });
        Ok(PyBytes::new(py, &raw))
    }
}
