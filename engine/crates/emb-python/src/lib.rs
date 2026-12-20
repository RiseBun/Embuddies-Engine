use pyo3::{exceptions::PyValueError, prelude::*};
mod curriculum;
mod ppo;
#[cfg(feature = "reference")]
mod reference;
use emb_dynamics::mimic::Pose;
#[pyfunction]
fn import_urdf(py: Python<'_>, path: std::path::PathBuf) -> PyResult<String> {
    py.allow_threads(|| emb_world::urdf::load(&path)).map_err(PyValueError::new_err)
}
#[pyfunction]
fn retarget(py: Python<'_>, path: Vec<Pose>, reference: Pose, target: Pose) -> PyResult<Vec<Pose>> {
    py.allow_threads(|| emb_dynamics::mimic::retarget(&path, reference, target))
        .map_err(PyValueError::new_err)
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
fn solid_recipe(py: Python<'_>, raw: String) -> PyResult<Mesh> {
    py.allow_threads(|| emb_geometry::recipe::recipe(raw.as_bytes()))
        .map_err(PyValueError::new_err)
}
#[pyfunction]
fn convex_cells(mesh: emb_geometry::sweep::Mesh) -> PyResult<Vec<emb_geometry::sweep::Mesh>> {
    emb_geometry::partition::decompose(mesh).map_err(PyValueError::new_err)
}
#[pyfunction]
fn weld_inertia(
    pieces: Vec<(f64, [f64; 3], [[f64; 3]; 3], [f64; 4])>,
) -> PyResult<emb_geometry::mass::Properties> {
    emb_geometry::mass::weld(pieces).map_err(PyValueError::new_err)
}
#[pyfunction]
fn compound_mass(py: Python<'_>, raw: String) -> PyResult<emb_geometry::mass::Properties> {
    py.allow_threads(|| emb_geometry::mass::from_json(raw.as_bytes()))
        .map_err(PyValueError::new_err)
}
#[pyfunction]
fn mesh_moments(mesh: emb_geometry::sweep::Mesh) -> PyResult<(f64, [f64; 3], [[f64; 3]; 3])> {
    emb_geometry::solid::moments(mesh).map_err(PyValueError::new_err)
}
type Mesh = emb_geometry::sweep::Mesh;
#[pyfunction]
#[pyo3(signature=(data,format,scale=[1.;3],convex=false,fit=None))]
fn decode_mesh(
    py: Python<'_>,
    data: &[u8],
    format: &str,
    scale: [f64; 3],
    convex: bool,
    fit: Option<f64>,
) -> PyResult<Mesh> {
    py.allow_threads(|| emb_geometry::asset::decode(data, format, scale, convex, fit))
        .map_err(PyValueError::new_err)
}
#[pyfunction]
fn encode_mesh<'py>(
    py: Python<'py>,
    mesh: Mesh,
    format: &str,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let data = py
        .allow_threads(|| emb_geometry::asset::encode(mesh, format))
        .map_err(PyValueError::new_err)?;
    Ok(pyo3::types::PyBytes::new(py, &data))
}
#[pyfunction]
fn convex_hull(py: Python<'_>, points: Vec<[f64; 3]>) -> PyResult<Mesh> {
    py.allow_threads(|| emb_geometry::hull::hull(points))
        .map_err(PyValueError::new_err)
}
#[pyfunction]
#[pyo3(signature = (params, pixel=None))]
fn orbit_camera(
    params: [f64; 4],
    pixel: Option<[f64; 2]>,
) -> PyResult<([usize; 2], [f64; 3], [[f64; 3]; 3], [f64; 4])> {
    let orbit = emb_dynamics::camera::orbit::Orbit::new(params).map_err(PyValueError::new_err)?;
    let c = &orbit.camera;
    let (size, k) = match pixel {
        Some(uv) => ([1, 1], orbit.pixel(uv).map_err(PyValueError::new_err)?),
        None => ([c.width, c.height], c.intrinsics),
    };
    Ok((size, c.origin, c.axes, k))
}
#[pyfunction]
fn orbit_drag(
    params: [f64; 4],
    start: [f64; 2],
    end: [f64; 2],
    depth: f64,
    axis: &str,
    snap: f64,
) -> PyResult<[[f64; 3]; 2]> {
    emb_dynamics::camera::orbit::Orbit::new(params)
        .and_then(|c| c.translate(start, end, depth, axis, snap))
        .map_err(PyValueError::new_err)
}
/// Convert an orthonormal frame (world-space column axes) to wxyz.
/// Select the largest component to remain stable at half-turns.
#[pyfunction]
fn frame_quat(axes: [[f64; 3]; 3]) -> PyResult<[f64; 4]> {
    let a = axes;
    for i in 0..3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        for u in 0..3 {
            let v = (u + 1) % 3;
            let w = (u + 2) % 3;
            let error = a[i][v] * a[j][w] - a[i][w] * a[j][v] - a[k][u];
            if !error.is_finite() || error.abs() > 1e-6 {
                return Err(PyValueError::new_err("improper frame"));
            }
        }
        if (a[i].iter().map(|x| x * x).sum::<f64>() - 1.).abs() > 1e-6 {
            return Err(PyValueError::new_err("non-unit frame"));
        }
    }
    let t = a[0][0] + a[1][1] + a[2][2];
    let mut q = [0.; 4];
    if t > 0. {
        q[0] = 1. + t;
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            q[i + 1] = a[j][k] - a[k][j]
        }
    } else {
        let i = (0..3).max_by(|&i, &j| a[i][i].total_cmp(&a[j][j])).unwrap();
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        q[0] = a[j][k] - a[k][j];
        q[i + 1] = 1. + 2. * a[i][i] - t;
        q[j + 1] = a[i][j] + a[j][i];
        q[k + 1] = a[i][k] + a[k][i];
    }
    let len = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    Ok(q.map(|x| x / len))
}
mod articulations;
mod cuda;
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<curriculum::ReachCurriculum>()?;
    m.add_function(wrap_pyfunction!(curriculum::score_reach, m)?)?;
    m.add_function(wrap_pyfunction!(articulations::fit_tactile, m)?)?;
    m.add_function(wrap_pyfunction!(articulations::tactile_logits, m)?)?;
    m.add_function(wrap_pyfunction!(articulations::pad_shear_ratios, m)?)?;
    m.add_function(wrap_pyfunction!(decode_mesh, m)?)?;
    m.add_class::<ppo::RustPpo>()?;
    m.add_class::<cuda::CudaPpo>()?;
    m.add_function(wrap_pyfunction!(ppo::tracking_rollout,m)?)?;
    m.add_function(wrap_pyfunction!(ppo::actor_rollout,m)?)?;
    m.add_class::<ppo::RustPolicy>()?;
    m.add_function(wrap_pyfunction!(frame_quat, m)?)?;
    m.add_function(wrap_pyfunction!(orbit_camera, m)?)?;
    m.add_function(wrap_pyfunction!(orbit_drag, m)?)?;
    m.add_function(wrap_pyfunction!(encode_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(convex_hull, m)?)?;
    m.add_function(wrap_pyfunction!(solid_recipe, m)?)?;
    m.add_function(wrap_pyfunction!(convex_cells, m)?)?;
    m.add_function(wrap_pyfunction!(compound_mass, m)?)?;
    m.add_function(wrap_pyfunction!(weld_inertia, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_moments, m)?)?;
    m.add_function(wrap_pyfunction!(primitive, m)?)?;
    m.add_function(wrap_pyfunction!(solid_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(sweep, m)?)?;
    m.add_function(wrap_pyfunction!(import_urdf, m)?)?;
    m.add_function(wrap_pyfunction!(retarget, m)?)?;
    m.add_function(wrap_pyfunction!(joint_spec, m)?)?;
    m.add_function(wrap_pyfunction!(compose_pose, m)?)?;
    m.add_function(wrap_pyfunction!(mug, m)?)?;
    m.add_function(wrap_pyfunction!(edit_scene, m)?)?;
    m.add_function(wrap_pyfunction!(sample_scene, m)?)?;
    m.add_function(wrap_pyfunction!(scene_transaction, m)?)?;
    m.add_function(wrap_pyfunction!(install_asset, m)?)?;
    m.add("HAS_CUDA_KERNEL", cuda::COMPILED)?;
    m.add_class::<cuda::CudaCamera>()?;
    m.add_class::<cuda::resident::ResidentReach>()?;
    m.add_class::<cuda::CudaBatch>()?;
    m.add_class::<cuda::CudaContacts>()?;
    m.add("HAS_MUJOCO", cfg!(feature = "reference"))?;
    #[cfg(feature = "reference")]
    reference::install(m)?;
    m.add_function(wrap_pyfunction!(tracking_window, m)?)?;
    m.add_class::<articulations::Pick>()?;
    m.add_function(wrap_pyfunction!(articulations::pick_batch, m)?)?;
    m.add_function(wrap_pyfunction!(articulations::locate, m)?)?;
    m.add_class::<articulations::CameraRows>()?;
    m.add_class::<articulations::VisualRig>()?;
    m.add_class::<articulations::CompiledScene>()?;
    m.add_class::<articulations::Dynamics>()?;
    m.add_class::<articulations::Checkpoint>()?;
    m.add_class::<articulations::Decision>()?;
    m.add_class::<articulations::ContactBatch>()?;
    m.add_class::<articulations::Articulations>()?;
    m.add_class::<Manipulation>()?;
    Ok(())
}
#[pyfunction]
fn edit_scene(py: Python<'_>, source: String, request: String) -> PyResult<(String, String)> {
    py.allow_threads(|| emb_world::edit::edit(&source, &request))
        .map_err(PyValueError::new_err)
}
#[pyfunction]
fn sample_scene(source: &str, seed: u64, index: u64, attempt: u64) -> PyResult<String> {
    emb_world::family::sample(source, seed, index, attempt).map_err(PyValueError::new_err)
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
