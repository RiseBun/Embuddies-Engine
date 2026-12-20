//! Transactional CUDA contact rollouts. Keep packed bodies and contact records
//! on device until the last step. A failed rollout must leave both mirrors at
//! the starting state, even if the driver cannot perform another upload.
use super::*;
use emb_agent::tracking::Batch;

// Device::new allocates slots 0..5. This slot belongs only to CudaContacts,
// not to the independent Device allocated by resident::Tracking.
const SPARE: usize = 6;
struct Rollout<'a> {
    batch: &'a mut CudaContacts,
    horizon: usize,
    completed: usize,
    tick: u64,
    joints: Vec<f64>,
    final_state: Option<Vec<f64>>,
    bytes: usize,
}
impl Drop for Rollout<'_> {
    fn drop(&mut self) {
        if self.completed != 0 {
            let gpu = self.batch.gpu.get_mut().unwrap_or_else(|e| e.into_inner());
            gpu.buffers.swap(1, SPARE);
        }
    }
}
impl CudaContacts {
    pub(crate) fn note_full(&mut self, horizon: usize) {
        self.last_read = horizon * self.state.len() * 8;
    }
    pub(crate) fn compact<T>(
        &mut self,
        horizon: usize,
        run: impl FnOnce(&mut dyn Batch) -> PyResult<T>,
    ) -> PyResult<T> {
        let mut tx = Rollout {
            tick: self.tick,
            batch: self,
            horizon,
            completed: 0,
            joints: Vec::new(),
            final_state: None,
            bytes: 0,
        };
        let result = run(&mut tx)?;
        let state = tx
            .final_state
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("missing final state"))?;
        tx.batch.state = state;
        tx.batch.tick = tx.tick;
        tx.batch.last_read = tx.bytes;
        tx.completed = 0; // commit. The starting state becomes scratch next time.
        Ok(result)
    }
}
impl Batch for Rollout<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.batch.state.len() / self.batch.stride, self.batch.n)
    }
    fn joints(&self, i: usize) -> (&[f64], &[f64]) {
        let n = self.batch.n;
        let (state, stride) = if let Some(v) = &self.final_state {
            (v, self.batch.stride)
        } else if self.completed == 0 {
            (&self.batch.state, self.batch.stride)
        } else {
            (&self.joints, 2 * n)
        };
        state[i * stride..i * stride + 2 * n].split_at(n)
    }
    fn advance(&mut self, actions: &[Vec<f64>], steps: usize) -> ResultD<()> {
        let (count, n) = self.shape();
        let tick = self.tick.checked_add(steps as u64).ok_or("tick overflow")?;
        if self.completed >= self.horizon
            || !(1..=512).contains(&steps)
            || n == 0
            || actions.len() != count
            || actions
                .iter()
                .any(|a| a.len() != n || a.iter().any(|x| !x.is_finite()))
        {
            return Err("invalid compact tracking step".into());
        }
        let mut commands = vec![0.; count * (2 * n + 1)];
        for (i, a) in actions.iter().enumerate() {
            commands[i * 2 * n..i * 2 * n + n].copy_from_slice(a);
        }
        let gpu = self.batch.gpu.get_mut().map_err(|_| "GPU lock")?;
        let _guard = gpu.enter()?;
        if gpu.buffers[SPARE] == 0 {
            let mut ptr = 0;
            unsafe {
                gpu.api.check(
                    (gpu.api.cuMemAlloc_v2)(&mut ptr, self.batch.state.len() * 8),
                    "reserve rollout state",
                )?;
            }
            gpu.buffers[SPARE] = ptr;
        }
        let last = self.completed + 1 == self.horizon;
        let next = gpu.step_inner(
            &commands,
            count as u32,
            n as u32,
            steps as u32,
            self.batch.dt,
            !last,
        )?;
        // step_inner swaps current and candidate only after validation.
        if self.completed == 0 {
            gpu.buffers.swap(2, SPARE);
        }
        self.completed += 1;
        self.bytes += next.len() * 8;
        self.tick = tick;
        if last {
            self.final_state = Some(next);
        } else {
            self.joints = next;
        }
        Ok(())
    }
}
impl Device {
    // Caller holds the CUDA context. Launch after the last physics chunk.
    // Commands are consumed, so reuse the upload slot for the packed reply.
    pub(super) unsafe fn gather(&mut self, count: u32, n: u32) -> ResultD<()> {
        let api = &self.api;
        if self.gather_fn.is_null() {
            let mut handle = null_mut();
            api.check(
                (api.cuModuleGetFunction)(&mut handle, self.module, c"gather_joints".as_ptr()),
                "resolve gather_joints",
            )?;
            self.gather_fn = handle;
        }
        let mut args = [
            std::ptr::addr_of!(self.buffers[2])
                .cast_mut()
                .cast::<c_void>(),
            std::ptr::addr_of!(self.buffers[3]).cast_mut().cast(),
            std::ptr::addr_of!(count).cast_mut().cast(),
            std::ptr::addr_of!(n).cast_mut().cast(),
            std::ptr::addr_of!(self.stride).cast_mut().cast(),
        ];
        api.check(
            (api.cuLaunchKernel)(
                self.gather_fn,
                count.div_ceil(4),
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
            "gather joint state",
        )
    }
}
