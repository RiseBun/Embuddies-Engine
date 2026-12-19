use emb_dynamics::{batch, Link, Model, State};
use pyo3::{exceptions::PyValueError, prelude::*};
type V = [f64; 3];
type Spec = (
    Option<usize>,
    bool,
    V,
    V,
    V,
    [f64; 4],
    [V; 3],
    [f64; 5],
    [f64; 2],
);
type View = (u64, Vec<f64>, Vec<f64>);
#[pyclass]
pub struct Articulations {
    models: Vec<Model>,
    states: Vec<State>,
    workers: usize,
}
#[pymethods]
impl Articulations {
    #[new]
    fn new(specs: Vec<(f64, Vec<Spec>)>, workers: usize) -> PyResult<Self> {
        if specs.is_empty() || specs.len() > 256 || !(1..=64).contains(&workers) {
            return Err(PyValueError::new_err("invalid world or worker count"));
        }
        let mut models = vec![];
        for (dt, spec) in specs {
            let links = spec
                .into_iter()
                .map(
                    |(
                        parent,
                        slide,
                        offset,
                        axis,
                        com,
                        rest,
                        inertia,
                        [mass, armature, damping, kp, gravcomp],
                        limits,
                    )| Link {
                        parent,
                        slide,
                        offset,
                        axis,
                        com,
                        rest,
                        inertia,
                        mass,
                        armature,
                        damping,
                        kp,
                        gravcomp,
                        limits,
                    },
                )
                .collect();
            models.push(Model::new(links, dt, [0., 0., -9.81]).map_err(PyValueError::new_err)?);
        }
        let states = models.iter().map(Model::zero).collect();
        Ok(Self {
            models,
            states,
            workers,
        })
    }
    fn observe(&self) -> Vec<View> {
        self.states
            .iter()
            .map(|s| (s.tick, s.q.clone(), s.v.clone()))
            .collect()
    }
    fn reset(&mut self) -> Vec<View> {
        self.states = self.models.iter().map(Model::zero).collect();
        self.observe()
    }
    fn step(
        &mut self,
        py: Python<'_>,
        actions: Vec<Vec<f64>>,
        steps: usize,
    ) -> PyResult<Vec<View>> {
        py.allow_threads(|| {
            batch(
                &self.models,
                &mut self.states,
                &actions,
                steps,
                self.workers,
            )
        })
        .map_err(PyValueError::new_err)?;
        Ok(self.observe())
    }
}
