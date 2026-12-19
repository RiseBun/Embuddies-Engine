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
