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
 cuMemAlloc_v2(*mut Pointer,usize),cuMemFree_v2(Pointer),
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
    name: String,
    buffers: [Pointer; 4],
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
    fn new(ordinal: i32, models: &[DeviceLink], width: usize) -> ResultD<Self> {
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
                name,
                buffers: [0; 4],
            };
            let _guard = gpu.enter()?;
            let code = CString::new(PTX).map_err(|e| e.to_string())?;
            api.check(
                (api.cuModuleLoadData)(&mut gpu.module, code.as_ptr().cast()),
                "load Rust PTX",
            )?;
            api.check(
                (api.cuModuleGetFunction)(&mut gpu.function, gpu.module, c"advance".as_ptr()),
                "resolve kernel",
            )?;
            let bytes = std::mem::size_of_val(models);
            for (addr, n) in gpu
                .buffers
                .iter_mut()
                .zip([bytes, width * 8, width * 8, width * 8])
            {
                api.check((api.cuMemAlloc_v2)(addr, n), "allocate GPU buffer")?;
            }
            api.check(
                (api.cuMemcpyHtoD_v2)(gpu.buffers[0], models.as_ptr().cast(), bytes),
                "upload links",
            )?;
            Ok(gpu)
        }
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
        let api = &self.api;
        let mut next = vec![0.; commands.len()];
        let bytes = std::mem::size_of_val(commands);
        unsafe {
            api.check(
                (api.cuMemcpyHtoD_v2)(self.buffers[3], commands.as_ptr().cast(), bytes),
                "upload actions",
            )?;
            let mut args = [null_mut(); 8];
            for i in 0..4 {
                args[i] = std::ptr::addr_of!(self.buffers[i]).cast_mut().cast();
            }
            args[4] = std::ptr::addr_of!(count).cast_mut().cast();
            args[5] = std::ptr::addr_of!(n).cast_mut().cast();
            args[6] = std::ptr::addr_of!(steps).cast_mut().cast();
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
            api.check(
                (api.cuMemcpyDtoH_v2)(next.as_mut_ptr().cast(), self.buffers[2], bytes),
                "read GPU candidate",
            )?;
        }
        if !next.iter().all(|x: &f64| x.is_finite()) {
            return Err("GPU rejected unstable batch".into());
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
        let gpu = Device::new(ordinal, &links, home.len()).map_err(PyRuntimeError::new_err)?;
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
