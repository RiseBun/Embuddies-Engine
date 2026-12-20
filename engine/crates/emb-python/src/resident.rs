//! Persistent GPU tracking environment. The policy only sees two staging
//! allocations. Neither Python addresses nor tensor strides enter a kernel.
use super::*;
use pyo3::types::PyDict;
use std::sync::Mutex;

// 0..6 belong to Device. The home row and both goal banks stay private.
const HOME: usize = 6;
const INPUT: usize = 7;
const OUTPUT: usize = 8;
const GOAL: usize = 9;
const NEXT_GOAL: usize = 10;
const STATUS: usize = 11;
struct Tracking {
    device: Device,
    prepare: Handle,
    score: Handle,
    count: u32,
    n: u32,
    stride: u32,
    dt: f64,
    steps: u64,
    resets: u64,
    calls: u64,
}
// Kernel handles belong to device.module and are used under the same lock.
unsafe impl Send for Tracking {}
impl Tracking {
    fn new(mut device: Device, home: Vec<f64>, n: usize, dt: f64) -> ResultD<Self> {
        if n == 0 {
            return Err("tracking needs at least one joint".into());
        }
        let stride = if device.stride == 0 {
            2 * n
        } else {
            device.stride as usize
        };
        let count = home.len() / stride;
        let _guard = device.enter()?;
        let api = &device.core.api;
        let mut prepare = null_mut();
        let mut score = null_mut();
        unsafe {
            for (ptr, name) in [
                (&mut prepare, c"prepare_reach"),
                (&mut score, c"score_reach"),
            ] {
                api.check(
                    (api.cuModuleGetFunction)(ptr, device.module, name.as_ptr()),
                    "resolve reach kernel",
                )?;
            }
            for (slot, bytes) in [
                (HOME, home.len() * 8),
                (INPUT, count * (n + 1) * 4),
                (OUTPUT, count * (3 * n + 2) * 4),
                (GOAL, count * n * 4),
                (NEXT_GOAL, count * n * 4),
                (STATUS, 4),
            ] {
                api.check(
                    (api.cuMemAlloc_v2)(&mut device.core.buffers[slot], bytes),
                    "allocate tracking buffer",
                )?;
                api.check(
                    (api.cuMemsetD32_v2)(device.buffers[slot], 0, bytes / 4),
                    "zero tracking buffer",
                )?;
            }
            api.check(
                (api.cuMemcpyHtoD_v2)(device.buffers[HOME], home.as_ptr().cast(), home.len() * 8),
                "upload home state",
            )?;
        }
        Ok(Self {
            device,
            prepare,
            score,
            count: count as u32,
            n: n as u32,
            stride: stride as u32,
            dt,
            steps: 0,
            resets: 0,
            calls: 0,
        })
    }
    fn advance(&mut self, steps: u32) -> ResultD<()> {
        if steps > 512 {
            return Err("step count exceeds 512".into());
        }
        let reset = (steps == 0) as u32;
        let d = &mut self.device;
        let _guard = d.enter()?;
        let api = &d.api;
        let b = &d.buffers;
        let mut status = 0u32;
        macro_rules! args {($($v:expr),*)=>{[ $(std::ptr::addr_of!($v).cast_mut().cast::<c_void>()),* ]}}
        unsafe {
            api.check((api.cuMemsetD32_v2)(b[STATUS], 0, 1), "clear status")?;
            let mut params = args![
                b[0],
                b[1],
                b[2],
                b[3],
                b[HOME],
                b[INPUT],
                b[GOAL],
                b[NEXT_GOAL],
                b[STATUS],
                self.count,
                self.n,
                self.stride,
                reset
            ];
            api.check(
                (api.cuLaunchKernel)(
                    self.prepare,
                    self.count.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    null_mut(),
                    params.as_mut_ptr(),
                    null_mut(),
                ),
                "prepare reach",
            )?;
            if steps != 0 {
                d.launch_candidate(self.count, self.n, steps, self.dt)?;
            }
            let mut params = args![
                b[0],
                b[2],
                b[NEXT_GOAL],
                b[OUTPUT],
                b[STATUS],
                self.count,
                self.n,
                self.stride
            ];
            api.check(
                (api.cuLaunchKernel)(
                    self.score,
                    self.count.div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    null_mut(),
                    params.as_mut_ptr(),
                    null_mut(),
                ),
                "score reach",
            )?;
            api.check(
                (api.cuMemcpyDtoH_v2)(std::ptr::addr_of_mut!(status).cast(), b[STATUS], 4),
                "read transaction status",
            )?;
        }
        self.calls += 1;
        if status & 1 != 0 {
            return Err("rejected normalized actions, goals or mask".into());
        }
        if status != 0 {
            return Err("rejected unstable tracking step or contact overflow".into());
        }
        d.buffers.swap(1, 2);
        d.buffers.swap(GOAL, NEXT_GOAL);
        self.steps += steps as u64;
        self.resets += reset as u64;
        Ok(())
    }
}
#[pyclass(frozen)]
pub struct ResidentReach(Arc<Mutex<Tracking>>);
#[pyclass(frozen)]
struct Exchange {
    owner: Arc<Mutex<Tracking>>,
    slot: usize,
}
#[pymethods]
impl Exchange {
    #[getter]
    fn __cuda_array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = self
            .owner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("device lock poisoned"))?;
        let width = if self.slot == INPUT {
            t.n + 1
        } else {
            3 * t.n + 2
        };
        let v = PyDict::new(py);
        v.set_item("shape", (t.count, width))?;
        v.set_item("typestr", "<f4")?;
        v.set_item("version", 2)?;
        v.set_item("data", (t.device.buffers[self.slot], false))?;
        Ok(v)
    }
}
impl ResidentReach {
    pub fn joints(batch: CudaBatch) -> PyResult<Self> {
        Self::create(batch.gpu, batch.home, batch.n, batch.dt)
    }
    pub fn contacts(batch: CudaContacts) -> PyResult<Self> {
        Self::create(batch.gpu, batch.state, batch.n, batch.dt)
    }
    fn create(gpu: Mutex<Device>, home: Vec<f64>, n: usize, dt: f64) -> PyResult<Self> {
        let d = gpu
            .into_inner()
            .map_err(|_| PyRuntimeError::new_err("device lock poisoned"))?;
        let t = Tracking::new(d, home, n, dt).map_err(PyRuntimeError::new_err)?;
        Ok(Self(Arc::new(Mutex::new(t))))
    }
}
#[pymethods]
impl ResidentReach {
    fn exchange(&self) -> (Exchange, Exchange) {
        let make = |slot| Exchange {
            owner: self.0.clone(),
            slot,
        };
        (make(INPUT), make(OUTPUT))
    }
    fn advance(&self, py: Python<'_>, steps: u32) -> PyResult<()> {
        py.allow_threads(|| {
            self.0
                .lock()
                .map_err(|_| "device lock poisoned".to_string())?
                .advance(steps)
        })
        .map_err(PyRuntimeError::new_err)
    }
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = self
            .0
            .lock()
            .map_err(|_| PyRuntimeError::new_err("device lock poisoned"))?;
        let v = PyDict::new(py);
        v.set_item("device", &t.device.name)?;
        v.set_item("worlds", t.count)?;
        v.set_item("joints", t.n)?;
        v.set_item("steps", t.steps)?;
        v.set_item("resets", t.resets)?;
        v.set_item("status_bytes", t.calls * 4)?;
        v.set_item("contacts", t.device.stride != 0)?;
        Ok(v)
    }
}
