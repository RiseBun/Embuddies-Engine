use emb_dynamics::{batch_drive, Link, Model, State};
use pyo3::{exceptions::PyValueError, prelude::*};
type V = [f64; 3];
use emb_dynamics::contact::policy;
use emb_dynamics::contact::tactile::{shear_ratio, Sensor};
#[pyfunction]
pub fn fit_tactile(
    py: Python<'_>,
    samples: Vec<[[f64; 6]; 2]>,
    labels: Vec<bool>,
    epochs: usize,
    seed: u64,
) -> PyResult<Vec<f64>> {
    py.allow_threads(|| policy::fit(&samples, &labels, epochs, seed))
        .map(|w| w.to_vec())
        .map_err(PyValueError::new_err)
}
#[pyfunction]
pub fn tactile_logits(
    py: Python<'_>,
    weights: Vec<f64>,
    samples: Vec<[[f64; 6]; 2]>,
) -> PyResult<Vec<f64>> {
    let w = policy::validate(&weights).map_err(PyValueError::new_err)?;
    py.allow_threads(|| {
        samples
            .into_iter()
            .map(|x| policy::score(w, x))
            .collect::<Option<Vec<_>>>()
    })
    .ok_or_else(|| PyValueError::new_err("nonfinite tactile inference"))
}
pub(crate) type ReflexOptions = (u32, u32, u32, u32, f64, f64, u32);
pub(crate) fn validate_reflex(
    specs: &SensorSpecs,
    options: ReflexOptions,
    count: usize,
    n: usize,
    base: &[Vec<f64>],
    alternate: &[Vec<f64>],
    loaded: bool,
) -> PyResult<()> {
    let (horizon, steps, begin, stop, floor, threshold, confirm) = options;
    if specs.len() != 2
        || specs[0].0.iter().any(|i| specs[1].0.contains(i))
        || !(1..=4096).contains(&horizon)
        || !(1..=512).contains(&steps)
        || begin > stop
        || stop > horizon
        || loaded != (stop > begin)
        || !(1..=horizon).contains(&confirm)
        || !floor.is_finite()
        || floor <= 0.
        || !threshold.is_finite()
        || threshold <= 0.
        || n == 0
        || [base, alternate].iter().any(|actions| {
            actions.len() != count
                || actions
                    .iter()
                    .any(|row| row.len() != n || !row.iter().all(|x| x.is_finite()))
        })
    {
        return Err(PyValueError::new_err(
            "invalid reflex sensors, schedule, thresholds or joint targets",
        ));
    }
    Ok(())
}
pub(crate) type SensorSpecs = Vec<(Vec<usize>, V, [f64; 4])>;
pub(crate) fn build_sensors(specs: SensorSpecs, count: usize) -> PyResult<Vec<Sensor>> {
    if specs.is_empty() || specs.len() > 256 {
        return Err(PyValueError::new_err("expected 1..256 sensors"));
    }
    specs
        .into_iter()
        .map(|(parts, origin, q)| {
            Sensor::new(parts, count, origin, q).map_err(PyValueError::new_err)
        })
        .collect()
}
#[pyfunction]
pub fn pad_shear_ratios(rows: Vec<[[f64; 6]; 2]>, floor: f64) -> PyResult<Vec<Option<f64>>> {
    rows.into_iter()
        .map(|pads| shear_ratio(pads, floor).map_err(PyValueError::new_err))
        .collect()
}

use emb_dynamics::camera::visual::{Rig, Surface};
#[pyclass(frozen)]
pub struct VisualRig(std::sync::Arc<Rig>);
type Source = (
    Option<usize>,
    pyo3::pybacked::PyBackedBytes,
    String,
    V,
    [f64; 4],
    V,
);
#[pymethods]
impl VisualRig {
    #[staticmethod]
    fn from_scene(py:Python<'_>,raw:&str,joints:Vec<String>,labels:Vec<(String,String)>)
        ->PyResult<(Self,Vec<V>,Vec<[f64;2]>,Vec<(String,String)>)>{
        let v=py.allow_threads(||emb_world::visual::from_json(raw,&joints,&labels)).map_err(PyValueError::new_err)?;
        Ok((Self(v.rig.into()),v.colors,v.materials,v.labels))
    }
    #[new]
    #[pyo3(signature=(hidden,sources,free=None,base=None))]
    fn new(py: Python<'_>, hidden: Vec<usize>, sources: Vec<Source>,
           free:Option<Vec<(usize,usize)>>,base:Option<&VisualRig>) -> PyResult<Self> {
        let base=base.map(|b|b.0.clone());
        if sources.len() > 1024
            || sources.iter().map(|s| s.1.len()).sum::<usize>() > 128 * 1024 * 1024
        {
            return Err(PyValueError::new_err("visual asset budget"));
        }
        py.allow_threads(move || {
            let mut parts = Vec::new();
            let mut triangles = 0;
            let mut points = 0;
            for (link, data, format, scale, q, pos) in sources {
                let (vertices, faces) = emb_geometry::asset::visual(&data, &format, scale, q, pos)?;
                triangles += faces.len();
                points += vertices.len();
                if triangles > 1_000_000 || points > 3_000_000 {
                    return Err("visual geometry budget".to_string());
                }
                parts.push(Surface {
                    link,
                    vertices,
                    faces,
                });
            }
            Rig::mounted(hidden, parts,free.as_deref().unwrap_or_default(),base.as_deref())
                .map(|r| Self(r.into()))
                .map_err(String::from)
        })
        .map_err(PyValueError::new_err)
    }
}
#[derive(FromPyObject, Clone)]
enum DriveSpec {
    Rigid(f64, f64, f64, Option<usize>),
    Compliant(f64, f64, f64, Option<usize>, [f64; 2]),
}
type Spec = (
    Option<usize>,
    bool,
    V,
    V,
    V,
    [f64; 4],
    [V; 3],
    [f64; 5],
    DriveSpec,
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
    fn demonstrations(
        &self,
        py: Python<'_>,
        link: usize,
        point: V,
        path: Vec<emb_dynamics::mimic::Pose>,
        reference: emb_dynamics::mimic::Pose,
        targets: Vec<emb_dynamics::mimic::Pose>,
        steps: usize,
    ) -> PyResult<
        Vec<(
            Vec<emb_dynamics::mimic::Pose>,
            Vec<emb_dynamics::mimic::Sample>,
            f64,
            f64,
        )>,
    > {
        if self.models.len() != 1
            || targets.is_empty()
            || targets.len() > 32
            || path.len() > 32768 / targets.len()
        {
            return Err(PyValueError::new_err(
                "invalid mechanism or demonstration batch size",
            ));
        }
        let model = &self.models[0];
        py.allow_threads(|| {
            std::thread::scope(|scope| {
                let mut jobs = Vec::new();
                for target in targets {
                    let source = &path;
                    let job = std::thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            let goals = emb_dynamics::mimic::retarget(source, reference, target)?;
                            let (samples, err, angle) =
                                model.demonstrate(link, point, &goals, steps)?;
                            Ok((goals, samples, err, angle))
                        })
                        .map_err(|_| "could not start demonstration worker")?;
                    jobs.push(job);
                }
                jobs.into_iter()
                    .map(|job| job.join().map_err(|_| "demonstration worker failed")?)
                    .collect::<Result<Vec<_>, &'static str>>()
            })
        })
        .map_err(PyValueError::new_err)
    }
    #[new]
    fn new(specs: Vec<(f64, Vec<Spec>)>, workers: usize) -> PyResult<Self> {
        if specs.is_empty() || specs.len() > 4096 || !(1..=64).contains(&workers) {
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
                        drive,
                        limits,
                    )| {
                        let (home, kd, effort, coupled, limit_response) = match drive {
                            DriveSpec::Rigid(h, k, e, c) => (h, k, e, c, None),
                            DriveSpec::Compliant(h, k, e, c, response) => {
                                (h, k, e, c, Some(response))
                            }
                        };
                        Link {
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
                            home,
                            kd,
                            effort,
                            coupled,
                            limits,
                            limit_response,
                        }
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
    #[pyo3(signature=(ordinal=0,indices=None))]
    fn resident(
        &self,
        ordinal: i32,
        indices: Option<Vec<usize>>,
    ) -> PyResult<crate::cuda::resident::ResidentReach> {
        crate::cuda::resident::ResidentReach::joints(self.cuda(ordinal, indices)?)
    }
    #[pyo3(signature=(ordinal=0,indices=None))]
    fn cuda(&self, ordinal: i32, indices: Option<Vec<usize>>) -> PyResult<crate::cuda::CudaBatch> {
        let models = match indices {
            Some(ids) => ids
                .into_iter()
                .map(|i| {
                    self.models
                        .get(i)
                        .ok_or_else(|| PyValueError::new_err("invalid CUDA model index"))
                })
                .collect::<PyResult<Vec<_>>>()?,
            None => self.models.iter().collect(),
        };
        crate::cuda::CudaBatch::create(&models, ordinal)
    }
    fn evaluate(
        &self,
        q: Vec<f64>,
        v: Vec<f64>,
        acc: Vec<f64>,
        link: usize,
        point: V,
    ) -> PyResult<(V, [V; 3], Vec<[f64; 6]>, Vec<f64>)> {
        self.models[0]
            .evaluate(&State { q, v, tick: 0 }, &acc, link, point)
            .map_err(PyValueError::new_err)
    }
    fn pick(
        &self,
        q: Vec<f64>,
        link: usize,
        tip: V,
        fingers: [usize; 2],
        goal: V,
        clearance: f64,
        height: f64,
        period: f64,
    ) -> PyResult<Pick> {
        emb_dynamics::pick::Pick::new(
            self.models[0].clone(),
            q,
            link,
            tip,
            fingers,
            goal,
            clearance,
            height,
            period,
        )
        .map(|pick| Pick(pick, Default::default()))
        .map_err(PyValueError::new_err)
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
    #[pyo3(signature=(actions,steps,efforts=None))]
    fn step(
        &mut self,
        py: Python<'_>,
        actions: Vec<Vec<f64>>,
        steps: usize,
        efforts: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Vec<View>> {
        py.allow_threads(|| {
            batch_drive(
                &self.models,
                &mut self.states,
                &actions,
                efforts.as_deref(),
                steps,
                self.workers,
            )
        })
        .map_err(PyValueError::new_err)?;
        Ok(self.observe())
    }
}

use emb_dynamics::contact::{Body, World};
type Convex = (Vec<V>, Vec<[usize; 3]>);
type Collider = (
    Option<usize>,
    String,
    V,
    f64,
    f64,
    V,
    [f64; 4],
    V,
    V,
    Option<Convex>,
    Option<(V, [V; 3])>,
    (usize, usize, V, [f64; 4], Option<usize>),
);
type Free = (usize, V, [f64; 4], V, V);
type Reaction = (usize, usize, V, V, f64, V);
pub(crate) type Observation = (View, Vec<Free>, Vec<Reaction>);
/// Immutable observation from one batch transaction. Pose rows never pass through Python lists.
#[pyclass(frozen)]
pub struct CameraRows {
    #[pyo3(get)]
    pub tick: u64,
    pub rows: Vec<Vec<f64>>,
}
#[pymethods]
impl CameraRows {
    fn __len__(&self) -> usize {
        self.rows.len()
    }
}
pub(crate) fn check_selection(ids: &[usize], n: usize) -> PyResult<()> {
    if ids.is_empty() || ids.len() > 256 || ids.iter().any(|&i| i >= n) {
        return Err(PyValueError::new_err("select 1..256 valid world indices"));
    }
    Ok(())
}
#[pyclass]
#[derive(Clone)]
pub struct ContactBatch {
    worlds: Vec<World>,
    workers: usize,
}
#[pymethods]
impl ContactBatch {
    #[pyo3(signature=(specs,base,alternate,loads,options,weights=None))]
    fn reflex(
        &mut self,
        py: Python<'_>,
        specs: SensorSpecs,
        base: Vec<Vec<f64>>,
        alternate: Vec<Vec<f64>>,
        loads: Option<Vec<Vec<[f64; 6]>>>,
        options: ReflexOptions,
        weights: Option<Vec<f64>>,
    ) -> PyResult<(Vec<i32>, usize, usize)> {
        let count = self.worlds.len();
        validate_reflex(
            &specs,
            options,
            count,
            self.worlds[0].state.q.len(),
            &base,
            &alternate,
            loads.is_some(),
        )?;
        let sensors = build_sensors(specs, self.worlds[0].part_count())?;
        let (horizon, steps, begin, stop, floor, threshold, confirm) = options;
        let mut next = self.clone();
        let mut triggers = vec![-1; count];
        let mut streak = vec![0; count];
        let network = weights
            .as_deref()
            .map(policy::validate)
            .transpose()
            .map_err(PyValueError::new_err)?;
        let mut actions = base;
        py.allow_threads(|| -> Result<(), String> {
            for k in 0..horizon {
                for (i, w) in next.worlds.iter().enumerate() {
                    let row = w.sense(&sensors)?;
                    streak[i] = if let Some(w) = network {
                        policy::streak(w, [row[0], row[1]], streak[i])
                    } else {
                        emb_dynamics::contact::reflex_streak(
                            [row[0], row[1]],
                            floor,
                            threshold,
                            streak[i],
                        )
                    }
                    .ok_or("invalid tactile sample")?;
                    if triggers[i] < 0 && streak[i] >= confirm {
                        triggers[i] = k as i32;
                        actions[i].clone_from(&alternate[i]);
                    }
                }
                let external = if k >= begin && k < stop {
                    loads.as_deref()
                } else {
                    None
                };
                next.advance_efforts(&actions, steps as usize, None, external)?;
            }
            Ok(())
        })
        .map_err(PyValueError::new_err)?;
        *self = next;
        Ok((triggers, 0, 0))
    }
    fn camera_rows(&self, indices: Vec<usize>) -> PyResult<CameraRows> {
        check_selection(&indices, self.worlds.len())?;
        let tick = self.worlds[indices[0]].state.tick;
        let mut rows = Vec::with_capacity(indices.len());
        for i in indices {
            let w = &self.worlds[i];
            if w.state.tick != tick {
                return Err(PyValueError::new_err("unsynchronized batch"));
            }
            rows.push(coordinates(w).0);
        }
        Ok(CameraRows { tick, rows })
    }
    #[new]
    fn new(
        dt: f64,
        spec: Vec<Spec>,
        geometry: Vec<Collider>,
        compliance: Vec<f64>,
        count: usize,
        workers: usize,
    ) -> PyResult<Self> {
        if !(1..=256).contains(&count) {
            return Err(PyValueError::new_err("world count"));
        }
        let mut robot = Articulations::new(vec![(dt, spec)], workers)?;
        let mounts = geometry
            .iter()
            .map(|g| {
                let (owner, part, offset, quat, exclude_link) = g.11;
                emb_dynamics::contact::Mount {
                    owner,
                    exclude_link,
                    part,
                    offset,
                    quat,
                }
            })
            .collect();
        let bodies = geometry
            .into_iter()
            .map(
                |(link, kind, half, mass, friction, p, quat, v, w, mesh, inertial, _)| {
                    use emb_dynamics::convex::Hull;
                    let hull = match kind.as_str() {
                        "box" | "sphere" => None,
                        "cylinder" => Some(Hull::cylinder(half[0], half[2])?.shared()),
                        "mesh" => {
                            let (v, f) = mesh.ok_or("missing hull")?;
                            Some(Hull::new(v, f)?.shared())
                        }
                        _ => return Err("unsupported collider"),
                    };
                    Ok(Body {
                        link,
                        sphere: kind == "sphere",
                        half,
                        mass,
                        friction,
                        p,
                        quat,
                        v,
                        w,
                        hull,
                        inertial,
                    })
                },
            )
            .collect::<Result<Vec<_>, &str>>()
            .map_err(PyValueError::new_err)?;
        let world = World::new(robot.models.remove(0), bodies)
            .and_then(|w| w.with_mounts(mounts))
            .and_then(|w| match compliance.as_slice() {
                [0., 0.] => Ok(w),
                [k, d] => w.with_compliance(Some([*k, *d])),
                [time, ratio, 1.] => w.with_relaxation(*time, *ratio),
                [time, ratio, 2.] => w.with_pyramid(*time, *ratio),
                _ => Err("invalid contact response"),
            })
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            worlds: vec![world; count],
            workers,
        })
    }
    #[pyo3(signature=(count,ordinal=0))]
    fn resident(
        &self,
        count: usize,
        ordinal: i32,
    ) -> PyResult<crate::cuda::resident::ResidentReach> {
        crate::cuda::resident::ResidentReach::contacts(self.cuda(count, ordinal)?)
    }
    fn sense(&self, py: Python<'_>, specs: SensorSpecs) -> PyResult<Vec<Vec<[f64; 6]>>> {
        let sensors = build_sensors(specs, self.worlds[0].part_count())?;
        py.allow_threads(|| {
            self.worlds
                .iter()
                .map(|w| w.sense(&sensors))
                .collect::<Result<_, _>>()
        })
        .map_err(PyValueError::new_err)
    }
    fn cuda(&self, count: usize, ordinal: i32) -> PyResult<crate::cuda::CudaContacts> {
        if self.worlds.len() != 1 {
            return Err(PyValueError::new_err(
                "CUDA requires a single world template",
            ));
        }
        crate::cuda::CudaContacts::create(&self.worlds[0], count, ordinal)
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
                        .map(|(i, b)| (w.part(i), b.p, b.quat, b.v, b.w))
                        .collect(),
                    w.contacts
                        .iter()
                        .map(|c| (c.a, c.b, c.point, c.normal, c.depth, c.impulse))
                        .collect(),
                )
            })
            .collect()
    }
    #[pyo3(signature=(actions,steps,efforts=None,loads=None,observe=true))]
    fn step(
        &mut self,
        py: Python<'_>,
        actions: Vec<Vec<f64>>,
        steps: usize,
        efforts: Option<Vec<Vec<f64>>>,
        loads: Option<Vec<Vec<[f64; 6]>>>,
        observe: bool,
    ) -> PyResult<Vec<Observation>> {
        py.allow_threads(|| {
            self.advance_efforts(&actions, steps, efforts.as_deref(), loads.as_deref())
        })
        .map_err(PyValueError::new_err)?;
        Ok(if observe { self.observe() } else { vec![] })
    }
}

use emb_runtime::native::NativeRuntime as Session;
use emb_runtime::task::PositionTask;
type ScoreRow = (f64, bool, bool, u64, f64);
type TrialRow = (f64, f64, bool, bool, usize, Vec<f64>);
use emb_world::native::{coordinates, Snapshot};

#[pyclass(frozen)]
pub struct Checkpoint(Snapshot);

/// Immutable compiled template; no Python collider tuples are constructed.
#[pyclass(frozen)]
pub struct CompiledScene(emb_world::scene::Scene);
#[pymethods]
impl CompiledScene {
    #[new]
    fn new(py: Python<'_>, raw: Vec<u8>) -> PyResult<Self> {
        py.allow_threads(|| emb_world::scene::compile(&raw))
            .map(Self)
            .map_err(PyValueError::new_err)
    }
    #[getter]
    fn dt(&self) -> f64 {
        self.0.dt
    }
    #[getter]
    fn joints(&self) -> Vec<String> {
        self.0.joints.clone()
    }
    #[getter]
    fn labels(&self) -> Vec<(String, String)> {
        self.0.labels.clone()
    }
    #[getter]
    fn owners(&self) -> Vec<(String, usize)> {
        self.0.free.clone()
    }
    #[getter]
    fn colliders(&self) -> usize {
        self.0.world.bodies().len()
    }
    fn dynamics(&self) -> Dynamics {
        Dynamics {
            session: Some(Session::new(self.0.world.clone())),
            task: None,
            dt: self.0.dt,
        }
    }
    fn batch(&self, py: Python<'_>, count: usize, workers: usize) -> PyResult<ContactBatch> {
        if !(1..=256).contains(&count) || !(1..=64).contains(&workers) {
            return Err(PyValueError::new_err("invalid world or worker count"));
        }
        Ok(py.allow_threads(|| ContactBatch {
            worlds: vec![self.0.world.clone(); count],
            workers,
        }))
    }
}

#[pyclass]
pub struct Dynamics {
    session: Option<Session>,
    task: Option<PositionTask>,
    dt: f64,
}
type Frame = (u64, u64, f64, Vec<f64>, Vec<f64>);
type Interval = (Frame, Vec<([f64; 3], Option<u32>, u32)>);
fn closed() -> PyErr {
    PyValueError::new_err("world closed")
}
impl Dynamics {
    fn get(&self) -> PyResult<&Session> {
        self.session.as_ref().ok_or_else(closed)
    }
    fn edit(&mut self) -> PyResult<&mut Session> {
        self.session.as_mut().ok_or_else(closed)
    }
}
#[pymethods]
impl Dynamics {
    #[new]
    fn new(
        dt: f64,
        spec: Vec<Spec>,
        geometry: Vec<Collider>,
        compliance: Vec<f64>,
    ) -> PyResult<Self> {
        let w = ContactBatch::new(dt, spec, geometry, compliance, 1, 1)?
            .worlds
            .remove(0);
        Ok(Self {
            task: None,
            session: Some(Session::new(w)),
            dt,
        })
    }
    fn observe(&self) -> PyResult<Frame> {
        let s = self.get()?;
        let w = s.world();
        let tick = w.state.tick;
        let (q, v) = coordinates(w);
        Ok((tick, s.epoch(), tick as f64 * self.dt, q, v))
    }
    fn contacts(&self) -> PyResult<Vec<Reaction>> {
        Ok(self
            .get()?
            .world()
            .contacts
            .iter()
            .map(|c| (c.a, c.b, c.point, c.normal, c.depth, c.impulse))
            .collect())
    }
    #[pyo3(signature=(action,epoch,until,effort=None))]
    fn step(
        &mut self,
        action: Vec<f64>,
        epoch: u64,
        until: u64,
        effort: Option<Vec<f64>>,
    ) -> PyResult<Frame> {
        self.edit()?
            .drive(&action, effort.as_deref(), epoch, until)
            .map_err(PyValueError::new_err)?;
        self.observe()
    }
    #[pyo3(signature=(action,steps,epoch,until,effort=None))]
    fn control_interval(
        &mut self,
        py: Python<'_>,
        action: Vec<f64>,
        steps: usize,
        epoch: u64,
        until: u64,
        effort: Option<Vec<f64>>,
    ) -> PyResult<Interval> {
        let session = self.edit()?;
        let parts = py
            .allow_threads(|| {
                session.control_interval(&action, effort.as_deref(), steps, epoch, until)
            })
            .map_err(PyValueError::new_err)?;
        Ok((
            self.observe()?,
            parts
                .into_iter()
                .map(|p| (p.impulse, p.first, p.active_steps))
                .collect(),
        ))
    }
    #[pyo3(signature=(goal,tolerance,horizon,decimation,level,hold=1,velocity=None))]
    fn begin_position(
        &mut self,
        goal: Vec<f64>,
        tolerance: f64,
        horizon: u64,
        decimation: usize,
        level: f64,
        hold: u64,
        velocity: Option<Vec<f64>>,
    ) -> PyResult<()> {
        let task = PositionTask::new(self.get()?, goal, tolerance, horizon, decimation, level)
            .and_then(|task| task.settling(hold, velocity))
            .map_err(PyValueError::new_err)?;
        self.task = Some(task);
        Ok(())
    }
    fn position_step(
        &mut self,
        py: Python<'_>,
        action: Vec<f64>,
    ) -> PyResult<(Interval, ScoreRow)> {
        let runtime = self.session.as_mut().ok_or_else(closed)?;
        let task = self
            .task
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("no position task"))?;
        let (row, parts) = py
            .allow_threads(|| task.step(runtime, &action))
            .map_err(PyValueError::new_err)?;
        let data = parts
            .into_iter()
            .map(|p| (p.impulse, p.first, p.active_steps))
            .collect();
        Ok((
            (self.observe()?, data),
            (
                row.reward,
                row.success,
                row.truncated,
                row.count,
                row.next_level,
            ),
        ))
    }
    fn propose_position(
        &self,
        py: Python<'_>,
        lookahead: usize,
        workers: usize,
    ) -> PyResult<(Vec<f64>, usize, Vec<(f64, bool)>)> {
        let runtime = self.get()?;
        let task = self
            .task
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no position task"))?;
        let (command, choice, rows) = py
            .allow_threads(|| task.propose(runtime, lookahead, workers))
            .map_err(PyValueError::new_err)?;
        Ok((
            command,
            choice,
            rows.into_iter()
                .map(|t| (t.cumulative, t.last.success))
                .collect(),
        ))
    }
    fn evaluate_position(
        &self,
        py: Python<'_>,
        paths: Vec<Vec<Vec<f64>>>,
        workers: usize,
    ) -> PyResult<Vec<TrialRow>> {
        let runtime = self.get()?;
        let task = self
            .task
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no position task"))?;
        let trials = py
            .allow_threads(|| task.evaluate(runtime, &paths, workers))
            .map_err(PyValueError::new_err)?;
        Ok(trials
            .into_iter()
            .map(|t| {
                (
                    t.cumulative,
                    t.last.reward,
                    t.last.success,
                    t.last.truncated,
                    t.steps,
                    t.q,
                )
            })
            .collect())
    }
    fn pause(&mut self, paused: bool) -> PyResult<Frame> {
        self.edit()?.pause(paused);
        self.observe()
    }
    fn predict(
        &mut self,
        prefix: Vec<Vec<f64>>,
        tails: Vec<Vec<Vec<f64>>>,
        ttl: f64,
    ) -> PyResult<Decision> {
        self.edit()?
            .predict(prefix, tails, ttl)
            .map(Decision)
            .map_err(PyValueError::new_err)
    }
    fn prefix_step(&mut self, d: &Decision) -> PyResult<Frame> {
        self.edit()?
            .prefix_step(&d.0)
            .map_err(PyValueError::new_err)?;
        self.observe()
    }
    fn commit(&mut self, d: &Decision, index: usize) -> PyResult<Frame> {
        self.edit()?
            .commit(&d.0, index)
            .map_err(PyValueError::new_err)?;
        self.observe()
    }
    fn snapshot(&self) -> PyResult<Checkpoint> {
        Ok(Checkpoint(self.get()?.snapshot()))
    }
    fn restore(&mut self, s: &Checkpoint) -> PyResult<Frame> {
        self.edit()?.restore(&s.0).map_err(PyValueError::new_err)?;
        self.observe()
    }
    #[pyo3(signature=(s,paths,efforts=None))]
    fn rollout(
        &self,
        py: Python<'_>,
        s: &Checkpoint,
        paths: Vec<Vec<Vec<f64>>>,
        efforts: Option<Vec<Vec<Vec<f64>>>>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let session = self.get()?;
        py.allow_threads(|| {
            session
                .rollout_drive(&s.0, &paths, efforts.as_deref())
                .map(|ws| ws.iter().map(|w| coordinates(w).0).collect())
        })
        .map_err(PyValueError::new_err)
    }
    #[pyo3(signature=(size,intrinsics,origin,axes,colors,materials=None,workers=1,samples=1,rig=None,gpu=None,poses=None))]
    fn render<'py>(
        &self,
        py: Python<'py>,
        size: [usize; 2],
        intrinsics: [f64; 4],
        origin: V,
        axes: [V; 3],
        colors: Vec<V>,
        materials: Option<Vec<[f64; 2]>>,
        workers: usize,
        samples: usize,
        rig: Option<&VisualRig>,
        gpu: Option<&crate::cuda::CudaCamera>,
        poses: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Vec<Bound<'py, pyo3::types::PyBytes>>> {
        let world = self.get()?.world();
        let poses: Option<Vec<Vec<f64>>> = match poses {
            Some(p) if p.is_instance_of::<CameraRows>() => {
                Some(p.extract::<PyRef<CameraRows>>()?.rows.clone())
            }
            Some(p) => Some(p.extract()?),
            None => None,
        };
        let camera = emb_dynamics::camera::Camera {
            width: size[0],
            height: size[1],
            intrinsics,
            origin,
            axes,
        };
        let image = py
            .allow_threads(|| {
                if let Some(dev) = gpu {
                    let encode = |w: &emb_dynamics::contact::World| {
                        camera
                            .gpu_frame(
                                w,
                                &colors,
                                materials.as_deref(),
                                samples,
                                rig.map(|r| r.0.as_ref()),
                            )
                            .map_err(String::from)
                    };
                    if let Some(q) = poses {
                        let n = q.len();
                        if n == 0
                            || n > 256
                            || n.saturating_mul(size[0]).saturating_mul(size[1]) > 4194304
                        {
                            return Err("invalid camera batch".to_owned());
                        }
                        let mut views = Vec::new();
                        let mut stride = None;
                        for row in q {
                            let view = encode(&world.replay(&row)?)?;
                            if stride.is_some_and(|s| s != view.len())
                                || views.len() + view.len() > 16_777_216
                            {
                                return Err("incompatible or oversized camera batch".to_owned());
                            }
                            stride = Some(view.len());
                            views.extend(view);
                        }
                        dev.capture(&views, rig.map(|r| &r.0), n as u32)
                    } else {
                        dev.capture(&encode(world)?, rig.map(|r| &r.0), 1)
                    }
                } else {
                    if poses.is_some() {
                        return Err("batch rendering requires CUDA".to_owned());
                    }
                    camera
                        .capture(
                            world,
                            &colors,
                            materials.as_deref(),
                            workers,
                            samples,
                            rig.map(|r| r.0.as_ref()),
                        )
                        .map_err(String::from)
                }
            })
            .map_err(PyValueError::new_err)?;
        Ok([image.rgb, image.depth, image.ids, image.normals]
            .iter()
            .map(|data| pyo3::types::PyBytes::new(py, data))
            .collect())
    }
    fn detached(&self) -> PyResult<Self> {
        Ok(Self {
            task: None,
            session: Some(self.get()?.clone()),
            dt: self.dt,
        })
    }
    fn replay(&self, q: Vec<f64>) -> PyResult<Self> {
        let world = self
            .get()?
            .world()
            .replay(&q)
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            task: None,
            session: Some(Session::new(world)),
            dt: self.dt,
        })
    }
    fn link_frames(&self) -> PyResult<Vec<(V, [V; 3])>> {
        Ok(self.get()?.world().link_frames())
    }
    fn initial_penetration(&self) -> PyResult<f64> {
        Ok(self.get()?.world().initial_penetration())
    }
    fn close(&mut self) {
        self.session = None;
    }
}

#[pyfunction]
pub fn locate(
    depth: Vec<f32>,
    size: [usize; 2],
    intrinsics: [f64; 4],
    origin: V,
    axes: [V; 3],
    bounds: [V; 2],
) -> PyResult<(V, V, usize)> {
    emb_dynamics::pick::locate(&depth, size, intrinsics, origin, axes, bounds)
        .map_err(PyValueError::new_err)
}
fn grip_mode(mode: &str) -> PyResult<emb_dynamics::pick::GripMode> {
    Ok(match mode {
        "position" => emb_dynamics::pick::GripMode::Position,
        "constant" => emb_dynamics::pick::GripMode::Constant,
        "adaptive" => emb_dynamics::pick::GripMode::Adaptive,
        _ => return Err(PyValueError::new_err("unknown grip mode")),
    })
}
#[pyclass]
pub struct Pick(emb_dynamics::pick::Pick, emb_dynamics::pick::Grip);
#[pymethods]
impl Pick {
    fn feedback(
        &mut self,
        q: Vec<f64>,
        reaction: [V; 2],
        mode: &str,
    ) -> PyResult<Option<(Vec<f64>, Vec<f64>)>> {
        self.1
            .feedback(&mut self.0, q, reaction, grip_mode(mode)?)
            .map_err(PyValueError::new_err)
    }
    fn command(&mut self, q: Vec<f64>, forces: [f64; 2]) -> PyResult<Option<(Vec<f64>, V)>> {
        self.0.command(q, forces).map_err(PyValueError::new_err)
    }
    fn stage(&self) -> &'static str {
        self.0.stage()
    }
}

type PickSpec = (
    [usize; 2],
    [f64; 4],
    V,
    [V; 3],
    [V; 2],
    usize,
    V,
    [usize; 2],
    f64,
    f64,
    String,
);
type PickSample = (
    &'static str,
    Vec<f64>,
    [f64; 2],
    Vec<f64>,
    Vec<f64>,
    Vec<[usize; 2]>,
    Vec<f64>,
    [f64; 2],
    [f64; 2],
    V,
);
type PickReport = (V, V, usize, &'static str, Vec<PickSample>);
#[pyfunction]
#[pyo3(signature=(worlds,specs,workers,cuda_device=None))]
pub fn pick_batch(
    py: Python<'_>,
    worlds: Vec<PyRef<'_, Dynamics>>,
    specs: Vec<PickSpec>,
    workers: usize,
    cuda_device: Option<i32>,
) -> PyResult<Vec<PickReport>> {
    use emb_dynamics::pick::{simulate_batch, Trial};
    if worlds.len() != specs.len() || worlds.len() > 256 {
        return Err(PyValueError::new_err("invalid trial specs"));
    }
    let mut trials = vec![];
    for (
        w,
        (
            [width, height],
            intrinsics,
            origin,
            axes,
            bounds,
            link,
            tip,
            fingers,
            clearance,
            lift,
            mode,
        ),
    ) in worlds.iter().zip(specs)
    {
        if width.saturating_mul(height) > 512 * 512 {
            return Err(PyValueError::new_err(
                "pick depth image exceeds 262144 pixels",
            ));
        }
        let camera = emb_dynamics::camera::Camera {
            width,
            height,
            intrinsics,
            origin,
            axes,
        };
        trials.push(Trial {
            world: w.get()?.world().clone(),
            camera,
            bounds,
            link,
            tip,
            fingers,
            clearance,
            lift,
            mode: grip_mode(&mode)?,
        });
    }
    drop(worlds);
    let logs = if let Some(ordinal) = cuda_device {
        py.allow_threads(|| crate::cuda::pick(&mut trials, ordinal))
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?
    } else {
        py.allow_threads(|| simulate_batch(&mut trials, workers))
            .map_err(PyValueError::new_err)?
    };
    Ok(logs
        .into_iter()
        .map(|result| match result {
            Ok(r) => (
                r.target,
                r.extent,
                r.pixels,
                r.status,
                r.rows
                    .into_iter()
                    .map(|s| {
                        (
                            s.stage, s.action, s.forces, s.q, s.v, s.pairs, s.effort, s.normal,
                            s.shear, s.shift,
                        )
                    })
                    .collect(),
            ),
            Err(e) => ([0.; 3], [0.; 3], 0, e, vec![]),
        })
        .collect())
}

use emb_agent::tracking::Batch;
impl Batch for ContactBatch {
    fn shape(&self) -> (usize, usize) {
        (self.worlds.len(), self.worlds[0].state.q.len())
    }
    fn joints(&self, i: usize) -> (&[f64], &[f64]) {
        let s = &self.worlds[i].state;
        (&s.q, &s.v)
    }
    fn advance(&mut self, actions: &[Vec<f64>], steps: usize) -> Result<(), String> {
        self.advance_efforts(actions, steps, None, None)
    }
}
impl ContactBatch {
    fn advance_efforts(
        &mut self,
        actions: &[Vec<f64>],
        steps: usize,
        efforts: Option<&[Vec<f64>]>,
        loads: Option<&[Vec<[f64; 6]>]>,
    ) -> Result<(), String> {
        if loads.is_some_and(|rows| {
            rows.len() != actions.len()
                || rows
                    .iter()
                    .any(|r| r.len() != self.worlds[0].bodies().len())
        }) {
            return Err("invalid wrench dimensions".into());
        }
        if actions.len() != self.worlds.len() || efforts.is_some_and(|e| e.len() != actions.len()) {
            return Err("batch shape".into());
        }
        let mut next = self.worlds.clone();
        let chunk = next.len().div_ceil(self.workers);

        std::thread::scope(|scope| -> Result<(), &'static str> {
            let mut handles = vec![];
            for (index, (batch, controls)) in next
                .chunks_mut(chunk)
                .zip(actions.chunks(chunk))
                .enumerate()
            {
                let offset = index * chunk;
                let mut advance = move || {
                    batch
                        .iter_mut()
                        .zip(controls)
                        .enumerate()
                        .try_for_each(|(j, (w, u))| {
                            w.advance_loaded(
                                u,
                                efforts.map(|e| e[offset + j].as_slice()),
                                loads.map_or(&[][..], |e| e[offset + j].as_slice()),
                                steps,
                            )
                        })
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
        })?;
        self.worlds = next;

        Ok(())
    }
}
impl Batch for Articulations {
    fn shape(&self) -> (usize, usize) {
        (self.states.len(), self.states[0].q.len())
    }
    fn joints(&self, i: usize) -> (&[f64], &[f64]) {
        let s = &self.states[i];
        (&s.q, &s.v)
    }
    fn advance(&mut self, actions: &[Vec<f64>], steps: usize) -> Result<(), String> {
        batch_drive(
            &self.models,
            &mut self.states,
            actions,
            None,
            steps,
            self.workers,
        )
        .map_err(String::from)
    }
}

#[pyclass]
pub struct Decision(emb_runtime::native::Decision);
type Candidate = (Vec<f64>, Vec<f64>, u64, usize, f64, f64);
#[pymethods]
impl Decision {
    fn wait(&self, py: Python<'_>) -> PyResult<(Vec<Candidate>, usize, f64, usize)> {
        py.allow_threads(|| {
            let p = self.0.wait()?;
            let ms = (p.finish - p.start).as_secs_f64() * 1000.;
            let workers = p.workers;
            let results = p
                .results
                .iter()
                .map(|o| {
                    (
                        o.qpos.clone(),
                        o.qvel.clone(),
                        o.tick,
                        o.contacts.contact_steps,
                        o.contacts.peak_impulse,
                        o.contacts.peak_depth,
                    )
                })
                .collect();
            Ok::<_, &'static str>((results, workers, ms, self.0.overlap()))
        })
        .map_err(PyValueError::new_err)
    }
    fn cancel(&self) {
        self.0.cancel();
    }
}
