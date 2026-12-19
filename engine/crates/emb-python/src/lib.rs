mod batch;
use emb_agent::{Action, Command, Observation};
use emb_physics::Snapshot;
use emb_runtime::Runtime;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::sync::Mutex;
type View = (u64, u64, f64, Vec<f64>, Vec<f64>);
fn view(o: Observation) -> View {
    (o.tick, o.epoch, o.time, o.qpos, o.qvel)
}
#[pyclass]
struct Native {
    runtime: Runtime,
    pool: Mutex<emb_branch::BranchPool>,
    lib: String,
    path: String,
}
#[pyclass(frozen)]
struct State {
    tick: u64,
    snap: Snapshot,
}
#[pymethods]
impl State {
    #[getter]
    fn model(&self) -> Vec<u8> {
        self.snap.model.to_vec()
    }
    #[getter]
    fn state(&self) -> Vec<f64> {
        self.snap.state.clone()
    }
    #[getter]
    fn version(&self) -> i32 {
        self.snap.version
    }
}
#[pymethods]
impl Native {
    #[new]
    fn new(lib: String, path: String, dt: f64) -> PyResult<Self> {
        let runtime = Runtime::new(lib.clone(), path.clone(), dt).map_err(PyValueError::new_err)?;
        Ok(Self {
            runtime,
            lib,
            path,
            pool: Mutex::default(),
        })
    }
    #[getter]
    fn id(&self) -> u64 {
        self.runtime.id
    }
    fn joint_state(
        &self,
        layout: Vec<(usize, usize, usize, usize)>,
    ) -> PyResult<(u64, Vec<(Vec<f64>, Vec<f64>)>)> {
        let (tick, _, _, q, v) = self.observe()?;
        let mut out = Vec::new();
        for (p, np, r, nr) in layout {
            let pos = q
                .get(p..p.saturating_add(np))
                .ok_or_else(|| PyValueError::new_err("bad qpos address"))?;
            let vel = v
                .get(r..r.saturating_add(nr))
                .ok_or_else(|| PyValueError::new_err("bad qvel address"))?;
            out.push((pos.to_vec(), vel.to_vec()));
        }
        Ok((tick, out))
    }
    fn observe(&self) -> PyResult<View> {
        self.send(Command::Read)
    }
    fn step(&self, py: Python<'_>, ctrl: Vec<f64>, epoch: u64, until: u64) -> PyResult<View> {
        py.allow_threads(|| self.send(Command::Step(Action { ctrl, epoch, until })))
    }
    fn keyframe(&self, index: usize) -> PyResult<View> {
        self.send(Command::Keyframe(index))
    }
    fn sample(
        &self,
        py: Python<'_>,
        ctrl: Vec<f64>,
        epoch: u64,
        until: u64,
        n: u32,
    ) -> PyResult<(View, Vec<(i32, i32, f64)>)> {
        py.allow_threads(|| {
            let (mut o, _) = self
                .runtime
                .request(Command::Sample(Action { ctrl, epoch, until }, n))
                .map_err(PyValueError::new_err)?;
            let contacts = std::mem::take(&mut o.contacts);
            Ok((view(o), contacts))
        })
    }
    fn pause(&self, paused: bool) -> PyResult<View> {
        self.send(if paused {
            Command::Pause
        } else {
            Command::Resume
        })
    }
    fn snapshot(&self) -> PyResult<State> {
        let (o, s) = self
            .runtime
            .request(Command::Save)
            .map_err(PyValueError::new_err)?;
        Ok(State {
            tick: o.tick,
            snap: s.unwrap(),
        })
    }
    // Only seed a freshly compiled candidate. Its model identity never comes from Python.
    fn _seed_candidate(&self, tick: u64, values: Vec<f64>) -> PyResult<View> {
        let mut state = self.snapshot()?;
        if state.tick != 0
            || tick == u64::MAX
            || values.len() != state.snap.state.len()
            || values.iter().any(|x| !x.is_finite())
        {
            return Err(PyValueError::new_err("invalid candidate integration state"));
        }
        state.tick = tick;
        state.snap.state = values;
        self.restore(&state)
    }
    fn restore(&self, state: &State) -> PyResult<View> {
        self.send(Command::Restore(state.tick, state.snap.clone()))
    }
    fn rollout(
        &self,
        py: Python<'_>,
        state: &State,
        actions: Vec<Vec<Vec<f64>>>,
    ) -> PyResult<Vec<Vec<f64>>> {
        self.send(Command::Read)?;
        py.allow_threads(move || {
            self.pool
                .lock()
                .map_err(|_| "branch pool unavailable".to_owned())?
                .evaluate(&self.lib, &self.path, &state.snap, actions)
        })
        .map_err(PyValueError::new_err)
    }
    fn close(&mut self) {
        self.runtime.close();
        self.pool = Mutex::default()
    }
}
impl Native {
    fn send(&self, c: Command) -> PyResult<View> {
        self.runtime
            .request(c)
            .map(|(o, _)| view(o))
            .map_err(PyValueError::new_err)
    }
}
#[pyfunction]
fn mug(binary: &str, output: &str, panda: &str, radius: f64, height: f64) -> PyResult<String> {
    let spec = emb_geometry::MugSpec {
        radius_m: radius,
        height_m: height,
        ..Default::default()
    };
    let asset = emb_geometry::generate_sculta_mug_for_mujoco(
        binary.as_ref(),
        output.as_ref(),
        &spec,
        panda.as_ref(),
    )
    .map_err(PyValueError::new_err)?;
    Ok(asset.mjcf_path.display().to_string())
}
#[pyfunction]
fn joint_spec(kind: &str, axis: [f64; 3], limits: [f64; 2]) -> PyResult<([f64; 3], f64, f64)> {
    let max = match kind {
        "hinge" => std::f64::consts::PI,
        "slide" => 2.,
        _ => return Err(PyValueError::new_err("invalid joint")),
    };
    let n = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
    let [lo, hi] = limits;
    if !n.is_finite()
        || n < 1e-6
        || !(-max..=0.).contains(&lo)
        || !(0.0..=max).contains(&hi)
        || hi - lo < 1e-4
    {
        return Err(PyValueError::new_err("invalid joint axis or range"));
    }
    Ok((axis.map(|x| x / n), lo, hi))
}

#[pyfunction]
fn compose_pose(
    origin: [f64; 3],
    parent: [f64; 4],
    offset: [f64; 3],
    local: [f64; 4],
) -> ([f64; 3], [f64; 4]) {
    let [w, x, y, z] = parent;
    let [a, b, c, d] = local;
    let [i, j, k] = offset;
    let (u, v, t) = (
        2. * (y * k - z * j),
        2. * (z * i - x * k),
        2. * (x * j - y * i),
    );
    (
        [
            origin[0] + i + w * u + y * t - z * v,
            origin[1] + j + w * v + z * u - x * t,
            origin[2] + k + w * t + x * v - y * u,
        ],
        [
            w * a - x * b - y * c - z * d,
            w * b + x * a + y * d - z * c,
            w * c - x * d + y * a + z * b,
            w * d + x * c - y * b + z * a,
        ],
    )
}

#[pyfunction]
fn sweep(profile: Vec<[f64; 2]>, path: Vec<[f64; 3]>) -> PyResult<emb_geometry::sweep::Mesh> {
    emb_geometry::sweep::sweep(profile, path).map_err(PyValueError::new_err)
}
mod articulations;
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sweep, m)?)?;
    m.add_function(wrap_pyfunction!(joint_spec, m)?)?;
    m.add_function(wrap_pyfunction!(compose_pose, m)?)?;
    m.add_function(wrap_pyfunction!(mug, m)?)?;
    m.add_function(wrap_pyfunction!(scene_transaction, m)?)?;
    m.add_function(wrap_pyfunction!(install_asset, m)?)?;
    m.add_function(wrap_pyfunction!(relocate, m)?)?;
    m.add_function(wrap_pyfunction!(tracking_window, m)?)?;
    m.add_class::<articulations::ContactBatch>()?;
    m.add_class::<articulations::Articulations>()?;
    m.add_class::<Manipulation>()?;
    m.add_class::<batch::Batch>()?;
    m.add_class::<Native>()?;
    m.add_class::<State>()
}
#[pyfunction]
fn scene_transaction(source: &str, edits: &str) -> PyResult<(String, String)> {
    emb_world::graph::transaction(source, edits).map_err(PyValueError::new_err)
}
#[pyfunction]
fn install_asset(
    py: Python<'_>,
    source: String,
    cache: String,
    digest: String,
) -> PyResult<String> {
    py.allow_threads(|| emb_world::graph::install(source.as_ref(), cache.as_ref(), &digest))
        .map_err(PyValueError::new_err)
}
#[pyfunction]
fn relocate(
    py: Python<'_>,
    lib: String,
    path: String,
    edits: Vec<(String, [f64; 3])>,
) -> PyResult<String> {
    py.allow_threads(|| emb_physics::MujocoRuntime::load(lib)?.relocate(&path, edits))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn tracking_window(
    py: Python<'_>,
    states: Vec<f64>,
    goals: Vec<f64>,
    width: usize,
    ticks: usize,
    tolerance: f64,
) -> PyResult<(Vec<bool>, f64, Vec<f64>)> {
    let m = py
        .allow_threads(|| emb_agent::metrics::tracking(&states, &goals, width, ticks, tolerance))
        .map_err(PyValueError::new_err)?;
    Ok((m.held, m.mae, m.peak))
}

#[pyclass]
struct Manipulation {
    monitor: emb_agent::manipulation::Monitor,
}
#[pymethods]
impl Manipulation {
    #[new]
    fn new(
        kind: &str,
        initial: [f64; 3],
        goal: [f64; 3],
        dt: f64,
        tolerance: f64,
        required: f64,
    ) -> PyResult<Self> {
        let task = kind.parse().map_err(PyValueError::new_err)?;
        Ok(Self {
            monitor: emb_agent::manipulation::Monitor::new(
                task, initial, goal, dt, tolerance, required,
            )
            .map_err(PyValueError::new_err)?,
        })
    }
    fn step(
        &mut self,
        tcp: [f64; 3],
        object: [f64; 3],
        forces: [f64; 3],
        travel: f64,
    ) -> PyResult<(f64, bool, bool, bool, bool, bool, f64)> {
        let o = self
            .monitor
            .step(tcp, object, forces, travel)
            .map_err(PyValueError::new_err)?;
        Ok((
            o.reward, o.success, o.grasped, o.lifted, o.carried, o.lost, o.error,
        ))
    }
}
