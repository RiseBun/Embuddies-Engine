use emb_agent::curriculum::{Curriculum, Reset};
use pyo3::{exceptions::PyValueError, prelude::*};
type Matrix = Vec<Vec<f32>>;
fn export(b: Reset) -> (Matrix, Matrix, Matrix) {
    (b.goals, b.gains, b.biases)
}

#[pyclass]
pub struct ReachCurriculum(Curriculum);
#[pymethods]
impl ReachCurriculum {
    #[new]
    fn new(worlds: usize, dof: usize, groups: usize, seed: u64) -> PyResult<Self> {
        Curriculum::new(worlds, dof, groups, seed)
            .map(Self)
            .map_err(PyValueError::new_err)
    }
    fn begin(&mut self) -> PyResult<(Matrix, Matrix, Matrix)> {
        self.0.begin().map(export).map_err(PyValueError::new_err)
    }
    fn stress(&self) -> (Matrix, Matrix, Matrix) {
        export(self.0.stress())
    }
    #[getter]
    fn levels(&self) -> Vec<usize> {
        self.0.levels().into_iter().map(usize::from).collect()
    }
    fn finish(&mut self, tail: &[u8]) -> PyResult<Vec<usize>> {
        self.0.finish(tail).map_err(PyValueError::new_err)
    }
}
#[pyfunction]
pub fn score_reach(rows: &[u8], dof: usize) -> PyResult<(Vec<f32>, Vec<bool>)> {
    if !(1..=64).contains(&dof) || rows.is_empty() || rows.len() % (12 * dof) != 0 {
        return Err(PyValueError::new_err("invalid f32 tracking batch"));
    }
    let mut reward = Vec::new();
    let mut ok = Vec::new();
    for row in rows.chunks_exact(12 * dof) {
        let at = |k: usize| f32::from_le_bytes(row[k * 4..k * 4 + 4].try_into().unwrap());
        let mut penalty = 0.;
        let mut held = true;
        for i in 0..dof {
            let (p, hit) = emb_dynamics::score_joint(at(i), at(i + dof), at(i + 2 * dof));
            penalty += p;
            held &= hit;
        }
        if !penalty.is_finite() {
            return Err(PyValueError::new_err("nonfinite tracking batch"));
        }
        reward.push(-penalty / dof as f32);
        ok.push(held);
    }
    Ok((reward, ok))
}
