//! Transactional tactile feedback. Only a completed rollout updates the
//! host mirror. Borrow the contact scratch space between physics launches.
use super::*;
use crate::articulations::{build_sensors, SensorSpecs};
use emb_dynamics::contact::{SensorFrame, Wrench};

const BACKUP: usize = 6; // Same exclusive role as actor/compact rollouts.
const LAYOUT: usize = 11;
const LIMIT: usize = 256;
type Commands = (
    Vec<Vec<f64>>,
    Option<Vec<Vec<f64>>>,
    Option<Vec<Vec<Wrench>>>,
);

struct Transaction<'a> {
    batch: &'a mut CudaContacts,
    advanced: bool,
}
impl Drop for Transaction<'_> {
    fn drop(&mut self) {
        if self.advanced {
            let gpu = self.batch.gpu.get_mut().unwrap_or_else(|p| p.into_inner());
            gpu.buffers.swap(1, BACKUP);
        }
    }
}
impl Device {
    fn prepare_sensors(&mut self, frames: &[SensorFrame], bytes: usize) -> ResultD<Handle> {
        let _ctx = self.enter()?;
        let mut handle = null_mut();
        unsafe {
            self.api.check(
                (self.api.cuModuleGetFunction)(
                    &mut handle,
                    self.module,
                    c"gather_tactile".as_ptr(),
                ),
                "resolve tactile kernel",
            )?;
            for (slot, size) in [
                (BACKUP, bytes),
                (LAYOUT, LIMIT * std::mem::size_of::<SensorFrame>()),
            ] {
                if self.buffers[slot] == 0 {
                    let mut ptr = 0;
                    self.api.check(
                        (self.api.cuMemAlloc_v2)(&mut ptr, size),
                        "reserve tactile buffer",
                    )?;
                    self.buffers[slot] = ptr;
                }
            }
            self.api.check(
                (self.api.cuMemcpyHtoD_v2)(
                    self.buffers[LAYOUT],
                    frames.as_ptr().cast(),
                    std::mem::size_of_val(frames),
                ),
                "upload sensor frames",
            )?;
        }
        Ok(handle)
    }
    fn sample_tactile(
        &self,
        kernel: Handle,
        count: u32,
        sensors: u32,
        n: u32,
        dt: f64,
    ) -> ResultD<Vec<Vec<Wrench>>> {
        let _ctx = self.enter()?;
        let total = count * sensors;
        let mut out = vec![[0.0_f64; 6]; total as usize];
        // Scratch is allocated per world and not read across solver calls.
        if sensors as usize * 48
            > emb_dynamics::contact::scratch_bytes(n as usize, self.stride as usize)
                .ok_or("invalid sensor stride")?
        {
            return Err("sensor workspace overflow".into());
        }
        let mut args = [
            std::ptr::addr_of!(self.buffers[1])
                .cast_mut()
                .cast::<c_void>(),
            std::ptr::addr_of!(self.buffers[LAYOUT]).cast_mut().cast(),
            std::ptr::addr_of!(self.buffers[4]).cast_mut().cast(),
            std::ptr::addr_of!(count).cast_mut().cast(),
            std::ptr::addr_of!(sensors).cast_mut().cast(),
            std::ptr::addr_of!(n).cast_mut().cast(),
            std::ptr::addr_of!(self.stride).cast_mut().cast(),
            std::ptr::addr_of!(dt).cast_mut().cast(),
        ];
        unsafe {
            self.api.check(
                (self.api.cuLaunchKernel)(
                    kernel,
                    total.div_ceil(128),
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
                "launch tactile kernel",
            )?;
            self.api.check(
                (self.api.cuMemcpyDtoH_v2)(
                    out.as_mut_ptr().cast(),
                    self.buffers[4],
                    total as usize * 48,
                ),
                "read tactile samples",
            )?;
        }
        if !out.iter().flatten().all(|v| v.is_finite()) {
            return Err("invalid state or tactile reading".into());
        }
        Ok(out
            .chunks_exact(sensors as usize)
            .map(|r| r.to_vec())
            .collect())
    }
    fn tactile_step(
        &mut self,
        commands: &[f64],
        count: u32,
        n: u32,
        steps: u32,
        dt: f64,
        loads: u32,
    ) -> ResultD<()> {
        let _ctx = self.enter()?;
        if commands.len() != count as usize * (2 * n as usize + 1 + 6 * loads as usize)
            || commands.len() > self.stride as usize * count as usize
            || (loads != 0
                && emb_dynamics::contact::width(n as usize, loads as usize) != self.stride as usize)
        {
            return Err("invalid tactile commands".into());
        }
        unsafe {
            self.api.check(
                (self.api.cuMemcpyHtoD_v2)(
                    self.buffers[3],
                    commands.as_ptr().cast(),
                    std::mem::size_of_val(commands),
                ),
                "upload tactile commands",
            )?;
            self.launch_loaded(count, n, steps, dt, loads)?;
        }
        self.buffers.swap(1, 2);
        Ok(())
    }
}

impl CudaContacts {
    pub(super) fn feedback(
        &mut self,
        py: Python<'_>,
        specs: SensorSpecs,
        policy: Py<PyAny>,
        horizon: u32,
        steps: u32,
    ) -> PyResult<(usize, usize)> {
        if !(1..=4096).contains(&horizon) || !(1..=512).contains(&steps) {
            return Err(PyValueError::new_err("invalid tactile horizon or steps"));
        }
        let end = self
            .tick
            .checked_add(horizon as u64 * steps as u64)
            .ok_or_else(|| PyValueError::new_err("tick overflow"))?;
        let frames = build_sensors(specs, self.parts)?
            .iter()
            .map(|s| s.device_frame())
            .collect::<Result<Vec<_>, _>>()
            .map_err(PyValueError::new_err)?;
        let count = (self.state.len() / self.stride) as u32;
        let sensors = frames.len() as u32;
        let bytes = self.state.len() * 8;
        let (n, dt) = (self.n as u32, self.dt);
        let kernel = self
            .gpu
            .get_mut()
            .unwrap()
            .prepare_sensors(&frames, bytes)
            .map_err(PyRuntimeError::new_err)?;
        let mut tx = Transaction {
            batch: self,
            advanced: false,
        };
        for i in 0..horizon {
            let readings = tx
                .batch
                .gpu
                .get_mut()
                .unwrap()
                .sample_tactile(kernel, count, sensors, n, dt)
                .map_err(PyRuntimeError::new_err)?;
            let (a, e, w): Commands = policy.call1(py, (i, readings))?.extract(py)?;
            let (commands, loads) = tx.batch.pack(a, steps, e, w)?;
            let gpu = tx.batch.gpu.get_mut().unwrap();
            py.allow_threads(|| gpu.tactile_step(&commands, count, n, steps, dt, loads))
                .map_err(PyRuntimeError::new_err)?;
            if !tx.advanced {
                gpu.buffers.swap(2, BACKUP);
                tx.advanced = true;
            }
        }
        let mut next = vec![0.0_f64; bytes / 8];
        let gpu = tx.batch.gpu.get_mut().unwrap();
        let _ctx = gpu.enter().map_err(PyRuntimeError::new_err)?;
        unsafe {
            gpu.api
                .check(
                    (gpu.api.cuMemcpyDtoH_v2)(next.as_mut_ptr().cast(), gpu.buffers[1], bytes),
                    "download tactile final state",
                )
                .map_err(PyRuntimeError::new_err)?;
        }
        if !next.iter().all(|v| v.is_finite()) {
            return Err(PyRuntimeError::new_err("invalid final tactile state"));
        }
        let sample_bytes = horizon as usize * count as usize * sensors as usize * 48;
        tx.batch.last_read = bytes + sample_bytes;
        tx.batch.state = next;
        tx.batch.tick = end;
        tx.advanced = false;
        Ok((sample_bytes, bytes))
    }
}
