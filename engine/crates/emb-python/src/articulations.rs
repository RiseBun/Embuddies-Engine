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

use emb_dynamics::contact::{Body, World};
type Collider = (Option<usize>, bool, V, f64, f64, V, [f64; 4], V, V);
type Free = (usize, V, [f64; 4], V, V);
type Reaction = (usize, usize, V, V, f64, V);
type Observation = (View, Vec<Free>, Vec<Reaction>);
#[pyclass]
#[derive(Clone)]
pub struct ContactBatch {
    worlds: Vec<World>,
    workers: usize,
}
#[pymethods]
impl ContactBatch {
    #[new]
    fn new(
        dt: f64,
        spec: Vec<Spec>,
        geometry: Vec<Collider>,
        count: usize,
        workers: usize,
    ) -> PyResult<Self> {
        if !(1..=256).contains(&count) {
            return Err(PyValueError::new_err("world count"));
        }
        let mut robot = Articulations::new(vec![(dt, spec)], workers)?;
        let bodies = geometry
            .into_iter()
            .map(|(link, sphere, half, mass, friction, p, quat, v, w)| Body {
                link,
                sphere,
                half,
                mass,
                friction,
                p,
                quat,
                v,
                w,
            })
            .collect();
        let world = World::new(robot.models.remove(0), bodies).map_err(PyValueError::new_err)?;
        Ok(Self {
            worlds: vec![world; count],
            workers,
        })
    }
    fn snapshot(&self) -> Self {
        self.clone()
    }
    fn observe(&self) -> Vec<Observation> {
        self.worlds
            .iter()
            .map(|w| {
                let s = &w.state;
                (
                    (s.tick, s.q.clone(), s.v.clone()),
                    w.bodies()
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| b.mass > 0.)
                        .map(|(i, b)| (i, b.p, b.quat, b.v, b.w))
                        .collect(),
                    w.contacts
                        .iter()
                        .map(|c| (c.a, c.b, c.point, c.normal, c.depth, c.impulse))
                        .collect(),
                )
            })
            .collect()
    }
    fn step(
        &mut self,
        py: Python<'_>,
        actions: Vec<Vec<f64>>,
        steps: usize,
    ) -> PyResult<Vec<Observation>> {
        if actions.len() != self.worlds.len() {
            return Err(PyValueError::new_err("batch shape"));
        }
        let mut next = self.worlds.clone();
        let chunk = next.len().div_ceil(self.workers);
        py.allow_threads(|| {
            std::thread::scope(|scope| -> Result<(), &'static str> {
                let mut handles = vec![];
                for (batch, controls) in next.chunks_mut(chunk).zip(actions.chunks(chunk)) {
                    let mut advance = move || {
                        batch
                            .iter_mut()
                            .zip(controls)
                            .try_for_each(|(w, u)| w.advance(u, steps))
                    };
                    if chunk == actions.len() {
                        return advance();
                    }
                    handles.push(scope.spawn(advance));
                }
                for h in handles {
                    h.join().map_err(|_| "worker panicked")??;
                }
                Ok(())
            })
        })
        .map_err(PyValueError::new_err)?;
        self.worlds = next;
        Ok(self.observe())
    }
}
