use pyo3::{exceptions::PyValueError, prelude::*};
#[cfg(feature = "reference")]
mod reference;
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
#[pyfunction]
fn primitive(kind: &str, size: [f64; 3]) -> PyResult<emb_geometry::sweep::Mesh> {
    emb_geometry::solid::primitive(kind, size).map_err(PyValueError::new_err)
}
#[pyfunction]
fn solid_mesh(
    mesh: emb_geometry::sweep::Mesh,
    scale: [f64; 3],
    quat: [f64; 4],
    pos: [f64; 3],
) -> PyResult<emb_geometry::sweep::Mesh> {
    emb_geometry::solid::transform(mesh, scale, quat, pos).map_err(PyValueError::new_err)
}
#[pyfunction]
fn convex_cells(mesh: emb_geometry::sweep::Mesh) -> PyResult<Vec<emb_geometry::sweep::Mesh>> {
    emb_geometry::partition::decompose(mesh).map_err(PyValueError::new_err)
}
#[pyfunction]
fn mesh_moments(mesh: emb_geometry::sweep::Mesh) -> PyResult<(f64, [f64; 3], [[f64; 3]; 3])> {
    emb_geometry::solid::moments(mesh).map_err(PyValueError::new_err)
}
mod articulations;
mod cuda;
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(convex_cells, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_moments, m)?)?;
    m.add_function(wrap_pyfunction!(primitive, m)?)?;
    m.add_function(wrap_pyfunction!(solid_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(sweep, m)?)?;
    m.add_function(wrap_pyfunction!(joint_spec, m)?)?;
    m.add_function(wrap_pyfunction!(compose_pose, m)?)?;
    m.add_function(wrap_pyfunction!(mug, m)?)?;
    m.add_function(wrap_pyfunction!(scene_transaction, m)?)?;
    m.add_function(wrap_pyfunction!(install_asset, m)?)?;
    m.add("HAS_CUDA_KERNEL", cuda::COMPILED)?;
    m.add_class::<cuda::CudaBatch>()?;
    m.add_class::<cuda::CudaContacts>()?;
    m.add("HAS_MUJOCO", cfg!(feature = "reference"))?;
    #[cfg(feature = "reference")]
    reference::install(m)?;
    m.add_function(wrap_pyfunction!(tracking_window, m)?)?;
    m.add_class::<articulations::Pick>()?;
    m.add_function(wrap_pyfunction!(articulations::pick_batch, m)?)?;
    m.add_function(wrap_pyfunction!(articulations::locate, m)?)?;
    m.add_class::<articulations::Dynamics>()?;
    m.add_class::<articulations::Checkpoint>()?;
    m.add_class::<articulations::ContactBatch>()?;
    m.add_class::<articulations::Articulations>()?;
    m.add_class::<Manipulation>()?;
    Ok(())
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
