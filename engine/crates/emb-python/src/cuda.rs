//! Optional CUDA driver binding. No vendor SDK or simulator at runtime.
//! Each batch retains a primary context. Never change the caller's context
//! outside an operation. Device allocations are private, never Python pointers.
use emb_dynamics::{DeviceLink, Model};
use libloading::Library;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use std::{
    ffi::{c_void, CString},
    ptr::{null, null_mut},
    sync::Arc,
};

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/device.ptx"));
pub const COMPILED: bool = !PTX.is_empty();
#[path = "actor.rs"]
mod actor;
pub use actor::CudaPpo;
#[path = "compact.rs"]
mod compact;
#[path = "resident.rs"]
pub mod resident;
#[path = "tactile.rs"]
mod tactile;
type Handle = *mut c_void;
type Pointer = u64;
type ResultD<T> = Result<T, String>;
type View = (u64, Vec<f64>, Vec<f64>);

macro_rules! driver {
    ($($name:ident($($arg:ty),*)),* $(,)?)=>{
        #[allow(non_snake_case)]
        struct Api{_driver:Library,$($name:unsafe extern "system" fn($($arg),*)->i32,)*}
        impl Api{
            unsafe fn load()->ResultD<Self>{
                #[cfg(windows)]
                let path=std::path::Path::new("C:\\Windows\\System32\\nvcuda.dll");
                #[cfg(not(windows))]
                let path="libcuda.so.1";
                let lib=Library::new(path).map_err(|e|e.to_string())?;
                Ok(Self{$($name:*lib.get(concat!(stringify!($name),"\0").as_bytes()).map_err(|e|e.to_string())?,)*_driver:lib})
            }
        }
    }
}
driver! {
 cuInit(u32),cuDeviceGet(*mut i32,i32),cuDeviceGetName(*mut i8,i32,i32),
 cuDevicePrimaryCtxRetain(*mut Handle,i32),cuDevicePrimaryCtxRelease_v2(i32),
 cuCtxPushCurrent_v2(Handle),cuCtxPopCurrent_v2(*mut Handle),
 cuModuleLoadData(*mut Handle,*const c_void),cuModuleUnload(Handle),
 cuModuleGetFunction(*mut Handle,Handle,*const i8),
 cuMemsetD32_v2(Pointer,u32,usize),cuMemAlloc_v2(*mut Pointer,usize),cuMemFree_v2(Pointer),
 cuMemcpyHtoD_v2(Pointer,*const c_void,usize),cuMemcpyDtoH_v2(*mut c_void,Pointer,usize),
 cuLaunchKernel(Handle,u32,u32,u32,u32,u32,u32,u32,Handle,*mut Handle,*mut Handle),
 cuGetErrorName(i32,*mut *const i8)
}
impl Api {
    fn check(&self, code: i32, op: &str) -> ResultD<()> {
        if code == 0 {
            return Ok(());
        }
        unsafe {
            let mut msg = null();
            if (self.cuGetErrorName)(code, &mut msg) == 0 && !msg.is_null() {
                return Err(format!(
                    "{op}: {}",
                    std::ffi::CStr::from_ptr(msg).to_string_lossy()
                ));
            }
        }
        Err(format!("{op}: CUDA error {code}"))
    }
}
struct Guard(Arc<Api>);
impl Drop for Guard {
    fn drop(&mut self) {
        unsafe {
            (self.0.cuCtxPopCurrent_v2)(&mut null_mut());
        }
    }
}
struct Device {
    api: Arc<Api>,
    ordinal: i32,
    ctx: Handle,
    module: Handle,
    function: Handle,
    gather_fn: Handle,
    actor_fn: Handle,
    actor_capacity: [usize; 5],
    learner: std::sync::Weak<()>,
    name: String,
    buffers: [Pointer; 12],
    stride: u32,
}
// SAFETY: exclusively owned driver handles may transfer between threads.
// All accesses push the retained context. Python holds exclusive mutable borrows.
unsafe impl Send for Device {}
impl Device {
    fn enter(&self) -> ResultD<Guard> {
        unsafe {
            self.api
                .check((self.api.cuCtxPushCurrent_v2)(self.ctx), "push context")?;
        }
        Ok(Guard(self.api.clone()))
    }
    fn context(ordinal: i32, stride: u32, kernel: &std::ffi::CStr) -> ResultD<Self> {
        if !COMPILED {
            return Err("CUDA kernel absent: build with EMB_CUDA_BUILD=1".into());
        }
        unsafe {
            let api = Arc::new(Api::load()?);
            api.check((api.cuInit)(0), "cuInit")?;
            let mut device = 0;
            api.check((api.cuDeviceGet)(&mut device, ordinal), "select GPU")?;
            let mut name = [0i8; 256];
            api.check(
                (api.cuDeviceGetName)(name.as_mut_ptr(), 255, device),
                "GPU name",
            )?;
            let name = std::ffi::CStr::from_ptr(name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let mut ctx = null_mut();
            api.check(
                (api.cuDevicePrimaryCtxRetain)(&mut ctx, device),
                "retain context",
            )?;
            let mut gpu = Self {
                api: api.clone(),
                ordinal: device,
                ctx,
                module: null_mut(),
                function: null_mut(),
                gather_fn: null_mut(),
                actor_fn: null_mut(),
                actor_capacity: [0; 5],
                learner: std::sync::Weak::new(),
                name,
                buffers: [0; 12],
                stride,
            };
            let _guard = gpu.enter()?;
            let code = CString::new(PTX).map_err(|e| e.to_string())?;
            api.check(
                (api.cuModuleLoadData)(&mut gpu.module, code.as_ptr().cast()),
                "load Rust PTX",
            )?;
            api.check(
                (api.cuModuleGetFunction)(&mut gpu.function, gpu.module, kernel.as_ptr()),
                "resolve kernel",
            )?;
            Ok(gpu)
        }
    }
    fn new(
        ordinal: i32,
        models: &[DeviceLink],
        width: usize,
        stride: u32,
        geometry: &[u64],
    ) -> ResultD<Self> {
        let mut gpu = Self::context(
            ordinal,
            stride,
            if stride == 0 {
                c"advance"
            } else {
                c"advance_contact"
            },
        )?;
        let _guard = gpu.enter()?;
        let api = gpu.api.clone();
        unsafe {
            let bytes = std::mem::size_of_val(models);
            let workspace = if stride == 0 {
                0
            } else {
                let worlds = width / stride as usize;
                if worlds == 0 || width % stride as usize != 0 || models.len() % worlds != 0 {
                    return Err("invalid CUDA batch dimensions".into());
                }
                let bytes =
                    emb_dynamics::contact::scratch_bytes(models.len() / worlds, stride as usize)
                        .ok_or("invalid CUDA contact stride")?;
                worlds.checked_mul(bytes).ok_or("GPU workspace overflow")?
            };
            for (addr, n) in gpu.buffers.iter_mut().zip([
                bytes,
                width * 8,
                width * 8,
                width * 8,
                workspace,
                std::mem::size_of_val(geometry),
            ]) {
                api.check((api.cuMemAlloc_v2)(addr, n.max(8)), "allocate GPU buffer")?;
            }
            api.check(
                (api.cuMemcpyHtoD_v2)(gpu.buffers[0], models.as_ptr().cast(), bytes),
                "upload links",
            )?;
            if !geometry.is_empty() {
                api.check(
                    (api.cuMemcpyHtoD_v2)(
                        gpu.buffers[5],
                        geometry.as_ptr().cast(),
                        std::mem::size_of_val(geometry),
                    ),
                    "upload collision hulls",
                )?;
            }
            Ok(gpu)
        }
    }
    // Caller holds this device's context. Writes candidate only.
    unsafe fn launch_candidate(&self, count: u32, n: u32, steps: u32, dt: f64) -> ResultD<()> {
        self.launch_loaded(count, n, steps, dt, 0)
    }
    unsafe fn launch_loaded(
        &self,
        count: u32,
        n: u32,
        steps: u32,
        dt: f64,
        load_count: u32,
    ) -> ResultD<()> {
        let api = &self.api;
        let mut args = [null_mut(); 12];
        args[11] = std::ptr::addr_of!(load_count).cast_mut().cast();
        args[10] = std::ptr::addr_of!(self.buffers[5]).cast_mut().cast();
        args[9] = std::ptr::addr_of!(self.buffers[4]).cast_mut().cast();
        args[8] = std::ptr::addr_of!(self.stride).cast_mut().cast();
        for i in 0..4 {
            args[i] = std::ptr::addr_of!(self.buffers[i]).cast_mut().cast();
        }
        args[4] = std::ptr::addr_of!(count).cast_mut().cast();
        args[5] = std::ptr::addr_of!(n).cast_mut().cast();
        // Limit each contact dispatch on Windows display GPUs. The initial
        // buffer remains immutable until all substeps have been validated.
        let mut remaining = steps;
        while remaining > 0 {
            let chunk = if self.stride == 0 {
                remaining
            } else {
                remaining.min(16)
            };
            args[6] = std::ptr::addr_of!(chunk).cast_mut().cast();
            args[7] = std::ptr::addr_of!(dt).cast_mut().cast();
            api.check(
                (api.cuLaunchKernel)(
                    self.function,
                    count.div_ceil(64),
                    1,
                    1,
                    64,
                    1,
                    1,
                    0,
                    null_mut(),
                    args.as_mut_ptr(),
                    null_mut(),
                ),
                "launch",
            )?;
            remaining -= chunk;
            args[1] = args[2];
        }
        Ok(())
    }
    fn reset(&self, state: &[f64]) -> ResultD<()> {
        let _guard = self.enter()?;
        unsafe {
            self.api.check(
                (self.api.cuMemcpyHtoD_v2)(
                    self.buffers[1],
                    state.as_ptr().cast(),
                    std::mem::size_of_val(state),
                ),
                "upload state",
            )
        }
    }
    fn step(
        &mut self,
        commands: &[f64],
        count: u32,
        n: u32,
        steps: u32,
        dt: f64,
    ) -> ResultD<Vec<f64>> {
        let _guard = self.enter()?;
        self.step_inner(commands, count, n, steps, dt, false)
    }
    // The caller holds the device context and validates control dimensions.
    fn step_inner(
        &mut self,
        commands: &[f64],
        count: u32,
        n: u32,
        steps: u32,
        dt: f64,
        compact: bool,
    ) -> ResultD<Vec<f64>> {
        self.step_loaded(commands, count, n, steps, dt, compact, 0)
    }
    fn step_loaded(
        &mut self,
        commands: &[f64],
        count: u32,
        n: u32,
        steps: u32,
        dt: f64,
        compact: bool,
        load_count: u32,
    ) -> ResultD<Vec<f64>> {
        if load_count > 0
            && (emb_dynamics::contact::width(n as usize, load_count as usize)
                != self.stride as usize
                || commands.len()
                    != count as usize * (2 * n as usize + 1 + 6 * load_count as usize))
        {
            return Err("invalid CUDA wrench buffer".into());
        }
        let api = self.api.clone();
        let mut next = vec![
            0.;
            if compact {
                count as usize * 2 * n as usize
            } else if self.stride == 0 {
                commands.len()
            } else {
                count as usize * self.stride as usize
            }
        ];
        let bytes = std::mem::size_of_val(commands);
        unsafe {
            api.check(
                (api.cuMemcpyHtoD_v2)(self.buffers[3], commands.as_ptr().cast(), bytes),
                "upload actions",
            )?;
            self.launch_loaded(count, n, steps, dt, load_count)?;
            if compact {
                self.gather(count, n)?;
            }
            api.check(
                (api.cuMemcpyDtoH_v2)(
                    next.as_mut_ptr().cast(),
                    self.buffers[if compact { 3 } else { 2 }],
                    next.len() * 8,
                ),
                "read GPU candidate",
            )?;
        }
        if !next.iter().all(|x: &f64| x.is_finite()) {
            return Err(if self.stride == 0 {
                "GPU rejected unstable batch"
            } else {
                "GPU contact solve failed: unstable state or more than 64 simultaneous contacts"
            }
            .into());
        }
        self.buffers.swap(1, 2);
        Ok(next)
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            if let Ok(_guard) = self.enter() {
                for ptr in self.buffers {
                    if ptr != 0 {
                        (self.api.cuMemFree_v2)(ptr);
                    }
                }
                if !self.module.is_null() {
                    (self.api.cuModuleUnload)(self.module);
                }
            }
            (self.api.cuDevicePrimaryCtxRelease_v2)(self.ordinal);
        }
    }
}

#[pyclass]
pub struct CudaBatch {
    gpu: std::sync::Mutex<Device>,
    n: usize,
    dt: f64,
    tick: u64,
    home: Vec<f64>,
    state: Vec<f64>,
}
impl CudaBatch {
    fn apply(&mut self, py: Python<'_>, commands: &[f64], steps: u32) -> PyResult<()> {
        let n = self.n;
        let count = self.state.len() / (2 * n);
        if !(1..=512).contains(&steps)
            || self.tick.checked_add(steps as u64).is_none()
            || commands.len() != self.state.len()
            || !commands.iter().all(|x| x.is_finite())
        {
            return Err(PyValueError::new_err("invalid CUDA control batch"));
        }
        let dt = self.dt;
        let gpu = self.gpu.get_mut().unwrap();
        self.state = py
            .allow_threads(|| gpu.step(commands, count as u32, n as u32, steps, dt))
            .map_err(PyRuntimeError::new_err)?;
        self.tick += steps as u64;

        Ok(())
    }
    pub fn create(models: &[&Model], ordinal: i32) -> PyResult<Self> {
        if models.is_empty() || models.len() > 16384 {
            return Err(PyValueError::new_err("expected 1..16384 GPU worlds"));
        }
        let mut links = vec![];
        let mut home = vec![];
        let dt = models[0].timestep();
        let n = models[0].zero().q.len();
        for m in models {
            let row = m.device_links().map_err(PyValueError::new_err)?;
            if row.len() != n || dt != m.timestep() {
                return Err(PyValueError::new_err("different CUDA dimensions or dt"));
            }
            links.extend(row);
            let init = m.zero();
            home.extend(init.q);
            home.extend(init.v);
        }
        let gpu =
            Device::new(ordinal, &links, home.len(), 0, &[]).map_err(PyRuntimeError::new_err)?;
        gpu.reset(&home).map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            gpu: std::sync::Mutex::new(gpu),
            n,
            dt,
            tick: 0,
            state: home.clone(),
            home,
        })
    }
}
#[pymethods]
impl CudaBatch {
    /// Contiguous little-endian [world, target/effort, joint] float64 input.
    /// Returns [world, q/v, joint]. No raw device pointer crosses Python.
    fn step_bytes<'py>(
        &mut self,
        py: Python<'py>,
        data: &[u8],
        steps: u32,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        if data.len() != self.state.len() * 8 {
            return Err(PyValueError::new_err("CUDA input byte count"));
        }
        let commands: Vec<_> = data
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        self.apply(py, &commands, steps)?;
        pyo3::types::PyBytes::new_with(py, self.state.len() * 8, |bytes| {
            for (dst, x) in bytes.chunks_exact_mut(8).zip(&self.state) {
                dst.copy_from_slice(&x.to_le_bytes());
            }
            Ok(())
        })
    }
    #[getter]
    fn device(&self) -> String {
        self.gpu.lock().unwrap().name.clone()
    }
    fn observe(&self) -> Vec<View> {
        self.state
            .chunks_exact(2 * self.n)
            .map(|row| (self.tick, row[..self.n].to_vec(), row[self.n..].to_vec()))
            .collect()
    }
    fn reset(&mut self) -> PyResult<Vec<View>> {
        self.gpu
            .get_mut()
            .unwrap()
            .reset(&self.home)
            .map_err(PyRuntimeError::new_err)?;
        self.tick = 0;
        self.state.clone_from(&self.home);
        Ok(self.observe())
    }
    #[pyo3(signature=(actions,steps,efforts=None))]
    fn step(
        &mut self,
        py: Python<'_>,
        actions: Vec<Vec<f64>>,
        steps: u32,
        efforts: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Vec<View>> {
        let n = self.n;
        let count = self.state.len() / (2 * n);
        let valid = |rows: &[Vec<f64>]| {
            rows.len() == count
                && rows
                    .iter()
                    .all(|r| r.len() == n && r.iter().all(|x| x.is_finite()))
        };
        if !(1..=512).contains(&steps)
            || self.tick.checked_add(steps as u64).is_none()
            || !valid(&actions)
            || efforts.as_deref().is_some_and(|u| !valid(u))
        {
            return Err(PyValueError::new_err(
                "invalid CUDA command dimensions, values or horizon",
            ));
        }
        let mut commands = vec![0.; self.state.len()];
        for (i, row) in commands.chunks_exact_mut(2 * n).enumerate() {
            row[..n].copy_from_slice(&actions[i]);
            if let Some(e) = &efforts {
                row[n..].copy_from_slice(&e[i]);
            }
        }
        self.apply(py, &commands, steps)?;
        Ok(self.observe())
    }
}

use crate::articulations::Observation;
use emb_dynamics::contact::{World, BODY_WORDS, HIT_WORDS};
#[pyclass(frozen)]
struct ContactSnapshot {
    owner: Arc<()>,
    tick: u64,
    state: Vec<f64>,
}
#[pyclass]
pub struct CudaContacts {
    parts: usize,
    free: Vec<bool>,
    last_read: usize,
    gpu: std::sync::Mutex<Device>,
    owner: Arc<()>,
    n: usize,
    stride: usize,
    dt: f64,
    tick: u64,
    state: Vec<f64>,
}
impl CudaContacts {
    fn pack(
        &self,
        actions: Vec<Vec<f64>>,
        steps: u32,
        efforts: Option<Vec<Vec<f64>>>,
        loads: Option<Vec<Vec<[f64; 6]>>>,
    ) -> PyResult<(Vec<f64>, u32)> {
        let count = self.state.len() / self.stride;
        let n = self.n;
        let valid = |rows: &Vec<Vec<f64>>| {
            rows.len() == count
                && rows
                    .iter()
                    .all(|a| a.len() == n && a.iter().all(|x| x.is_finite()))
        };
        if !(1..=512).contains(&steps)
            || self.tick.checked_add(steps as u64).is_none()
            || !valid(&actions)
            || efforts.as_ref().is_some_and(|u| !valid(u))
        {
            return Err(PyValueError::new_err(
                "invalid CUDA contact action batch or step count",
            ));
        }
        let mut commands = vec![0.; count * (2 * n + 1)];
        let mut load_count = 0;
        if let Some(rows) = loads {
            if rows.len() != count
                || rows.iter().any(|r| {
                    r.len() != self.free.len()
                        || r.iter().zip(&self.free).any(|(w, free)| {
                            !w.iter().all(|x| x.is_finite()) || (!free && *w != [0.; 6])
                        })
                })
            {
                return Err(PyValueError::new_err("invalid free-body wrench"));
            }
            load_count = self.free.len() as u32;
            commands.extend(rows.into_iter().flatten().flatten());
        }
        for (i, u) in actions.iter().enumerate() {
            commands[i * 2 * n..i * 2 * n + n].copy_from_slice(u);
            if let Some(e) = &efforts {
                commands[i * 2 * n + n..(i + 1) * 2 * n].copy_from_slice(&e[i])
            }
        }
        Ok((commands, load_count))
    }
    pub fn create(w: &World, count: usize, ordinal: i32) -> PyResult<Self> {
        if !(1..=4096).contains(&count) {
            return Err(PyValueError::new_err("CUDA contacts expect 1..4096 worlds"));
        }
        let (m, row) = w.device_record().map_err(PyValueError::new_err)?;
        let n = w.state.q.len();
        let links = if n == 0 {
            vec![]
        } else {
            m.device_links()
                .map_err(PyValueError::new_err)?
                .repeat(count)
        };
        let state = row.repeat(count);
        let mut geometry = vec![count as u64; count];
        geometry.extend(w.device_geometry());
        let gpu = Device::new(ordinal, &links, state.len(), row.len() as u32, &geometry)
            .map_err(PyRuntimeError::new_err)?;
        gpu.reset(&state).map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            gpu: std::sync::Mutex::new(gpu),
            owner: Arc::new(()),
            stride: row.len(),
            parts: w.part_count(),
            free: w.bodies().iter().map(|b| b.mass > 0.).collect(),
            last_read: 0,
            n,
            dt: m.timestep(),
            tick: w.state.tick,
            state,
        })
    }
}
#[pymethods]
impl CudaContacts {
    #[getter]
    fn tracking_bytes(&self) -> (usize, usize) {
        (self.last_read, self.state.len() * 8)
    }
    fn camera_rows(&self, indices: Vec<usize>) -> PyResult<crate::articulations::CameraRows> {
        crate::articulations::check_selection(&indices, self.state.len() / self.stride)?;
        let mut rows = Vec::with_capacity(indices.len());
        for i in indices {
            let x = &self.state[i * self.stride..(i + 1) * self.stride];
            let mut row = x[..self.n].to_vec();
            let n = x[2 * self.n + 2] as usize;
            let start = 2 * self.n + 4;
            for body in x[start..start + n * BODY_WORDS].chunks_exact(BODY_WORDS) {
                if body[16] > 0. {
                    row.extend_from_slice(&body[..7])
                }
            }
            rows.push(row);
        }
        Ok(crate::articulations::CameraRows {
            rows,
            tick: self.tick,
        })
    }
    #[getter]
    fn device(&self) -> String {
        self.gpu.lock().unwrap().name.clone()
    }
    #[getter]
    fn workspace_bytes(&self) -> usize {
        emb_dynamics::contact::scratch_bytes(self.n, self.stride).expect("validated dimensions")
            * (self.state.len() / self.stride)
    }
    fn snapshot(&self) -> ContactSnapshot {
        ContactSnapshot {
            owner: self.owner.clone(),
            tick: self.tick,
            state: self.state.clone(),
        }
    }
    fn restore(&mut self, s: &ContactSnapshot) -> PyResult<()> {
        if !Arc::ptr_eq(&self.owner, &s.owner) {
            return Err(PyValueError::new_err("foreign CUDA contact snapshot"));
        }
        self.gpu
            .get_mut()
            .unwrap()
            .reset(&s.state)
            .map_err(PyRuntimeError::new_err)?;
        self.tick = s.tick;
        self.state.clone_from(&s.state);
        Ok(())
    }
    #[pyo3(signature=(specs,base,alternate,loads,options,weights=None))]
    fn reflex(
        &mut self,
        py: Python<'_>,
        specs: crate::articulations::SensorSpecs,
        base: Vec<Vec<f64>>,
        alternate: Vec<Vec<f64>>,
        loads: Option<Vec<Vec<[f64; 6]>>>,
        options: crate::articulations::ReflexOptions,
        weights: Option<Vec<f64>>,
    ) -> PyResult<(Vec<i32>, usize, usize)> {
        self.reflex_run(py, specs, base, alternate, loads, options, weights)
    }
    fn tactile_rollout(
        &mut self,
        py: Python<'_>,
        specs: crate::articulations::SensorSpecs,
        policy: Py<PyAny>,
        horizon: u32,
        steps: u32,
    ) -> PyResult<(usize, usize)> {
        self.feedback(py, specs, policy, horizon, steps)
    }
    fn sense(
        &self,
        py: Python<'_>,
        specs: crate::articulations::SensorSpecs,
    ) -> PyResult<Vec<Vec<[f64; 6]>>> {
        let sensors = crate::articulations::build_sensors(specs, self.parts)?;
        let start = 2 * self.n + 4 + self.free.len() * BODY_WORDS;
        py.allow_threads(|| {
            let mut hits = Vec::new();
            self.state
                .chunks_exact(self.stride)
                .map(|x| {
                    hits.clear();
                    for a in x[start..]
                        .chunks_exact(HIT_WORDS)
                        .take(x[2 * self.n + 3] as usize)
                    {
                        hits.push(emb_dynamics::contact::Contact {
                            a: a[0] as usize,
                            b: a[1] as usize,
                            point: [a[2], a[3], a[4]],
                            normal: [a[5], a[6], a[7]],
                            depth: a[8],
                            impulse: [a[9], a[10], a[11]],
                        })
                    }
                    sensors
                        .iter()
                        .map(|s| s.read(&hits, self.dt))
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(PyValueError::new_err)
    }
    fn observe(&self) -> Vec<Observation> {
        let n = self.n;
        self.state
            .chunks_exact(self.stride)
            .map(|x| {
                let mut free = vec![];
                let mut hits = vec![];
                let count = x[2 * n + 2] as usize;
                let (rows, out) = x[2 * n + 4..].split_at(count * BODY_WORDS);
                for a in rows.chunks_exact(BODY_WORDS) {
                    if a[16] > 0. {
                        free.push((
                            a[34] as usize,
                            [a[0], a[1], a[2]],
                            [a[3], a[4], a[5], a[6]],
                            [a[7], a[8], a[9]],
                            [a[10], a[11], a[12]],
                        ))
                    }
                }
                for a in out.chunks_exact(HIT_WORDS).take(x[2 * n + 3] as usize) {
                    hits.push((
                        a[0] as usize,
                        a[1] as usize,
                        [a[2], a[3], a[4]],
                        [a[5], a[6], a[7]],
                        a[8],
                        [a[9], a[10], a[11]],
                    ))
                }
                (
                    (self.tick, x[..n].to_vec(), x[n..2 * n].to_vec()),
                    free,
                    hits,
                )
            })
            .collect()
    }
    #[pyo3(signature=(actions,steps,efforts=None,loads=None,observe=true))]
    fn step(
        &mut self,
        py: Python<'_>,
        actions: Vec<Vec<f64>>,
        steps: u32,
        efforts: Option<Vec<Vec<f64>>>,
        loads: Option<Vec<Vec<[f64; 6]>>>,
        observe: bool,
    ) -> PyResult<Vec<Observation>> {
        let (commands, load_count) = self.pack(actions, steps, efforts, loads)?;
        let count = self.state.len() / self.stride;
        let n = self.n;
        let dt = self.dt;
        let gpu = self.gpu.get_mut().unwrap();
        self.state = py
            .allow_threads(|| {
                let _guard = gpu.enter()?;
                gpu.step_loaded(
                    &commands,
                    count as u32,
                    n as u32,
                    steps,
                    dt,
                    false,
                    load_count,
                )
            })
            .map_err(PyRuntimeError::new_err)?;
        self.tick += steps as u64;
        Ok(if observe { self.observe() } else { vec![] })
    }
}

// Batched closed-loop manipulation. Geometry is immutable per scenario;
// feedback and controller phase remain separate for every environment.
use emb_dynamics::pick::{PickLoop, ResultLog, Trial};
pub(crate) fn pick(
    trials: &mut [Trial],
    ordinal: i32,
) -> ResultD<Vec<Result<ResultLog, &'static str>>> {
    let count = trials.len();
    if !(1..=256).contains(&count) {
        return Err("CUDA pick expects 1..256 trials".into());
    }
    let n = trials[0].world.state.q.len();
    let mut geometry = vec![0u64; count];
    let mut links = vec![];
    let mut home = vec![];
    let mut stride = 0;
    let mut dt = 0.;
    let mut runners: Vec<Result<PickLoop, &'static str>> = Vec::new();
    for (i, t) in trials.iter().enumerate() {
        let (m, row) = t.world.device_record()?;
        if i == 0 {
            stride = row.len();
            dt = m.timestep()
        }
        if t.world.state.q.len() != n || row.len() != stride || dt != m.timestep() {
            return Err("CUDA pick requires matching joint and collider counts and dt".into());
        }
        links.extend(m.device_links()?);
        home.extend(row);
        geometry[i] = geometry.len() as u64;
        geometry.extend(t.world.device_geometry());
        runners.push(t.begin())
    }
    let mut gpu = Device::new(ordinal, &links, home.len(), stride as u32, &geometry)?;
    gpu.reset(&home)?;
    let mut done = vec![false; count];
    for _ in 0..600 {
        let mut commands = vec![0.; count * (2 * n + 1)];
        let (u, skip) = commands.split_at_mut(count * 2 * n);
        let mut active = false;
        for i in 0..count {
            skip[i] = 1.;
            if done[i] {
                continue;
            }
            let Ok(runner) = &mut runners[i] else {
                continue;
            };
            match runner.command(&trials[i]) {
                Ok(Some((target, effort))) => {
                    u[2 * i * n..(2 * i + 1) * n].copy_from_slice(&target);
                    u[(2 * i + 1) * n..(2 * i + 2) * n].copy_from_slice(&effort);
                    skip[i] = 0.;
                    active = true
                }
                Ok(None) => done[i] = true,
                Err(e) => runners[i] = Err(e),
            }
        }
        if !active {
            break;
        }
        let states = gpu.step(&commands, count as u32, n as u32, 10, dt)?;
        for (i, x) in states.chunks_exact(stride).enumerate() {
            if commands[count * 2 * n + i] != 0. {
                continue;
            }
            let t = &mut trials[i];
            t.world.sync_device(x, 10)?;
            if let Ok(runner) = &mut runners[i] {
                runner.observe(
                    t,
                    commands[2 * i * n..(2 * i + 1) * n].to_vec(),
                    commands[(2 * i + 1) * n..(2 * i + 2) * n].to_vec(),
                );
            }
        }
    }
    Ok(runners
        .into_iter()
        .map(|r| r.map(PickLoop::finish))
        .collect())
}

use emb_dynamics::camera::{gpu, visual::Rig, Image};
struct Renderer {
    device: Device,
    capacity: [usize; 3],
    rig: Option<Arc<Rig>>,
    geometry_words: usize,
    uploads: u64,
}
impl Renderer {
    fn reserve(&mut self, i: usize, bytes: usize) -> ResultD<()> {
        let d = &mut self.device;
        if self.capacity[i] < bytes.max(8) {
            unsafe {
                let mut next = 0;
                d.api.check(
                    (d.api.cuMemAlloc_v2)(&mut next, bytes.max(8)),
                    "allocate camera buffer",
                )?;
                if d.buffers[i] != 0 {
                    if let Err(e) = d
                        .api
                        .check((d.api.cuMemFree_v2)(d.buffers[i]), "release camera buffer")
                    {
                        (d.api.cuMemFree_v2)(next);
                        return Err(e);
                    }
                }
                d.buffers[i] = next;
                self.capacity[i] = bytes.max(8);
            }
        }
        Ok(())
    }
    fn capture(&mut self, frame: &[f64], rig: Option<&Arc<Rig>>, batch: u32) -> ResultD<Image> {
        let _guard = self.device.enter()?;
        let count = frame[0] as usize * frame[1] as usize * batch as usize;
        let api = self.device.api.clone();
        self.reserve(0, frame.len() * 8)?;
        self.reserve(2, count * 21)?;
        unsafe {
            if let Some(r) = rig {
                if !self.rig.as_ref().is_some_and(|old| Arc::ptr_eq(old, r)) {
                    let geo = gpu::geometry(r);
                    self.rig = None;
                    self.reserve(1, geo.len() * 8)?;
                    api.check(
                        (api.cuMemcpyHtoD_v2)(
                            self.device.buffers[1],
                            geo.as_ptr().cast(),
                            geo.len() * 8,
                        ),
                        "upload visual BVHs",
                    )?;
                    self.geometry_words = geo.len();
                    self.rig = Some(r.clone());
                    self.uploads += 1;
                }
            } else {
                self.reserve(1, 8)?;
            }
            let d = &self.device;
            api.check(
                (api.cuMemcpyHtoD_v2)(d.buffers[0], frame.as_ptr().cast(), frame.len() * 8),
                "upload camera pose",
            )?;
            let flen = frame.len() as u64;
            let glen = if rig.is_some() {
                self.geometry_words as u64
            } else {
                0
            };
            let mut output = vec![0u8; 21 * count];
            // Bound each dispatch even on a display GPU.
            for start in (0..count as u32).step_by(65536) {
                let mut args = [
                    std::ptr::addr_of!(d.buffers[0]).cast_mut().cast(),
                    std::ptr::addr_of!(flen).cast_mut().cast(),
                    std::ptr::addr_of!(d.buffers[1]).cast_mut().cast(),
                    std::ptr::addr_of!(glen).cast_mut().cast(),
                    std::ptr::addr_of!(d.buffers[2]).cast_mut().cast(),
                    std::ptr::addr_of!(start).cast_mut().cast(),
                    std::ptr::addr_of!(batch).cast_mut().cast(),
                ];
                api.check(
                    (api.cuLaunchKernel)(
                        d.function,
                        (count as u32 - start).min(65536).div_ceil(128),
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        null_mut(),
                        args.as_mut_ptr(),
                        null_mut(),
                    ),
                    "camera kernel",
                )?;
            }
            api.check(
                (api.cuMemcpyDtoH_v2)(output.as_mut_ptr().cast(), d.buffers[2], output.len()),
                "read camera planes",
            )?;
            Ok(Image {
                depth: output[..count * 4].to_vec(),
                normals: output[count * 4..count * 16].to_vec(),
                ids: output[count * 16..count * 18].to_vec(),
                rgb: output[count * 18..].to_vec(),
            })
        }
    }
}
#[pyclass(frozen)]
pub struct CudaCamera(std::sync::Mutex<Renderer>);
impl CudaCamera {
    pub(crate) fn capture(
        &self,
        frame: &[f64],
        rig: Option<&Arc<Rig>>,
        batch: u32,
    ) -> ResultD<Image> {
        let mut image = self
            .0
            .lock()
            .map_err(|_| "camera lock poisoned")?
            .capture(frame, rig, batch)?;
        if frame[19] > 0. && frame[18] >= 10. {
            image.finish_studio(frame[0] as usize, frame[1] as usize);
        }
        Ok(image)
    }
}
#[pymethods]
impl CudaCamera {
    #[new]
    fn new(py: Python<'_>, ordinal: i32) -> PyResult<Self> {
        let device = py
            .allow_threads(|| Device::context(ordinal, 0, c"camera_pixel"))
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self(std::sync::Mutex::new(Renderer {
            device,
            capacity: [0; 3],
            rig: None,
            geometry_words: 0,
            uploads: 0,
        })))
    }
    fn stats(&self) -> PyResult<(String, u64, usize)> {
        let r = self
            .0
            .lock()
            .map_err(|_| PyRuntimeError::new_err("camera lock poisoned"))?;
        Ok((r.device.name.clone(), r.uploads, r.capacity.iter().sum()))
    }
}

// Only unpack the joint prefix for PPO. Contact records stay in the packed state.
macro_rules! tracking_batch {
    ($batch:ty,$stride:expr,$extra:expr) => {
        impl emb_agent::tracking::Batch for $batch {
            fn shape(&self) -> (usize, usize) {
                (self.state.len() / $stride(self), self.n)
            }
            fn joints(&self, i: usize) -> (&[f64], &[f64]) {
                let s = &self.state[i * $stride(self)..];
                s[..2 * self.n].split_at(self.n)
            }
            fn advance(&mut self, actions: &[Vec<f64>], steps: usize) -> Result<(), String> {
                let (count, n) = self.shape();
                if !(1..=512).contains(&steps)
                    || self.tick.checked_add(steps as u64).is_none()
                    || actions.len() != count
                    || actions
                        .iter()
                        .any(|a| a.len() != n || a.iter().any(|x| !x.is_finite()))
                {
                    return Err("invalid CUDA tracking command".into());
                }
                let mut commands = vec![0.; count * (2 * n + $extra)];
                for (i, a) in actions.iter().enumerate() {
                    commands[i * 2 * n..i * 2 * n + n].copy_from_slice(a);
                }
                self.state = self.gpu.get_mut().map_err(|_| "GPU lock")?.step(
                    &commands,
                    count as u32,
                    n as u32,
                    steps as u32,
                    self.dt,
                )?;
                self.tick += steps as u64;
                Ok(())
            }
        }
    };
}
tracking_batch!(CudaContacts, |b: &CudaContacts| b.stride, 1);
tracking_batch!(CudaBatch, |b: &CudaBatch| 2 * b.n, 0);
