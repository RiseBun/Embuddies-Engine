//! CUDA joint and contact stepping. Applications should use ContactBatch.
use crate::{Api, Context, Guard, Handle, Pointer, ResultD};
use emb_dynamics::{contact::World, DeviceLink};
use std::{ffi::c_void, ptr::null_mut, sync::Arc};

pub struct RawDevice {
    pub api: Arc<Api>,
    context: Arc<Context>,
    pub module: Handle,
    function: Handle,
    gather_fn: Handle,
    #[cfg(feature = "research")]
    pub(crate) actor_fn: Handle,
    #[cfg(feature = "research")]
    pub(crate) actor_capacity: [usize; 5],
    #[cfg(feature = "research")]
    pub(crate) learner: std::sync::Weak<()>,
    pub name: String,
    pub buffers: [Pointer; 12],
    pub stride: u32,
}
// SAFETY: exclusively owned driver handles may transfer between threads.
// Rebuilt batches share only the immutable module and primary context.
// All accesses push that context. Each batch owns separate buffers and
// submits independent kernel arguments. The last owner unloads the module.
unsafe impl Send for RawDevice {}
impl RawDevice {
    pub fn enter(&self) -> ResultD<Guard> {
        self.context.enter()
    }
    fn context(context: Arc<Context>, stride: u32) -> ResultD<Self> {
        Ok(Self {
            api: context.api(),
            module: context.module(),
            function: context.function(),
            name: context.name().into(),
            context,
            gather_fn: null_mut(),
            #[cfg(feature = "research")]
            actor_fn: null_mut(),
            #[cfg(feature = "research")]
            actor_capacity: [0; 5],
            #[cfg(feature = "research")]
            learner: std::sync::Weak::new(),
            buffers: [0; 12],
            stride,
        })
    }
    /// # Safety
    /// Low-level extension entry point. All records must originate from
    /// validated engine models. The owner must preserve allocation sizes,
    /// handle lifetimes and the kernel ABI, including on reset and drop.
    pub unsafe fn new(
        ordinal: i32,
        models: &[DeviceLink],
        width: usize,
        stride: u32,
        geometry: &[u64],
    ) -> ResultD<Self> {
        let kernel = if stride == 0 {
            c"advance"
        } else {
            c"advance_contact"
        };
        let context = Arc::new(Context::new(ordinal, kernel)?);
        unsafe { Self::allocate(context, models, width, stride, geometry) }
    }
    // Same contract as new. The supplied context must resolve the correct kernel.
    unsafe fn allocate(
        context: Arc<Context>,
        models: &[DeviceLink],
        width: usize,
        stride: u32,
        geometry: &[u64],
    ) -> ResultD<Self> {
        let mut gpu = Self::context(context, stride)?;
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
    pub unsafe fn launch_candidate(&self, count: u32, n: u32, steps: u32, dt: f64) -> ResultD<()> {
        self.launch_loaded(count, n, steps, dt, 0)
    }
    pub unsafe fn launch_loaded(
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
        // A contact lane executes an entire iterative solve, often with a
        // different number of impacts. Spread small batches across SMs. For
        // larger batches widen the blocks gradually to recover occupancy.
        // The joint-only kernel keeps its fixed 64-thread indexing.
        let lanes = if self.stride == 0 {
            64
        } else {
            count.div_ceil(32).clamp(1, 64).next_power_of_two()
        };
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
                    count.div_ceil(lanes),
                    1,
                    1,
                    lanes,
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
    pub fn reset(&self, state: &[f64]) -> ResultD<()> {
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
    pub fn step(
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
    pub fn step_inner(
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
    pub fn step_loaded(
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
impl Drop for RawDevice {
    fn drop(&mut self) {
        unsafe {
            if let Ok(_guard) = self.enter() {
                for ptr in self.buffers {
                    if ptr != 0 {
                        (self.api.cuMemFree_v2)(ptr);
                    }
                }
            }
        }
    }
}
impl RawDevice {
    // Caller holds the CUDA context. Launch after the last physics chunk.
    // Commands are consumed, so reuse the upload slot for the packed reply.
    unsafe fn gather(&mut self, count: u32, n: u32) -> ResultD<()> {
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

/// Reuse compiled contact kernels across non-overlapping batches. No device
/// state, training buffers or model geometry is retained by this factory.
pub struct ContactModule(Arc<Context>);
impl ContactModule {
    pub fn load(ordinal: i32) -> ResultD<Self> {
        Ok(Self(Arc::new(Context::new(ordinal, c"advance_contact")?)))
    }
    pub fn batch(&self, templates: &[&World], count: usize) -> ResultD<ContactBatch> {
        ContactBatch::build(templates, count, || Ok(self.0.clone()))
    }
}

/// Owned CUDA batch. Different geometry and inertial properties can share a
/// launch iff joint count, collider count and timestep match. The device
/// keeps the full contact cache even on the compact readback path.
pub struct ContactBatch {
    pub(crate) device: RawDevice,
    pub(crate) home: Vec<f64>,
    joints: Vec<f64>,
    n: usize,
    count: usize,
    pub(crate) dt: f64,
    elapsed: u64,
}
impl ContactBatch {
    pub fn new(ordinal: i32, templates: &[&World], count: usize) -> ResultD<Self> {
        Self::build(templates, count, || {
            Ok(Arc::new(Context::new(ordinal, c"advance_contact")?))
        })
    }
    /// Compile the replacement world into fresh buffers without reloading PTX.
    /// Neither the current simulation nor its resident history is mutated.
    pub fn rebuild(&self, templates: &[&World], count: usize) -> ResultD<Self> {
        Self::build(templates, count, || Ok(self.device.context.clone()))
    }
    fn build(
        templates: &[&World],
        count: usize,
        context: impl FnOnce() -> ResultD<Arc<Context>>,
    ) -> ResultD<Self> {
        if !(1..=4096).contains(&count) || templates.is_empty() || templates.len() > count {
            return Err("expected 1..4096 worlds and at least one lane per template".into());
        }
        let n = templates[0].state.q.len();
        let mut packed = Vec::new();
        let mut geometry = vec![0; count];
        for w in templates {
            let (model, row) = w.device_record()?;
            let links = if n == 0 {
                vec![]
            } else {
                model.contact_device_links()?
            };
            if w.state.q.len() != n || links.len() != n || !row.iter().all(|x| x.is_finite()) {
                return Err("invalid CUDA lane dimensions or state".into());
            }
            let offset = geometry.len() as u64;
            geometry.extend(w.device_geometry());
            packed.push((model.timestep(), links, row, offset));
        }
        let dt = packed[0].0;
        let stride = packed[0].2.len();
        let mut home = Vec::with_capacity(stride * count);
        let mut models = Vec::with_capacity(n * count);
        for i in 0..count {
            let (step, links, row, offset) = &packed[i % packed.len()];
            if *step != dt || row.len() != stride {
                return Err("incompatible timestep or collider count".into());
            }
            geometry[i] = *offset;
            models.extend_from_slice(links);
            home.extend_from_slice(row);
        }
        // SAFETY: each link, row and geometry offset is derived from the same
        // validated lane. No raw storage is reachable through ContactBatch.
        let device = unsafe {
            RawDevice::allocate(context()?, &models, home.len(), stride as u32, &geometry)?
        };
        let mut batch = Self {
            device,
            home,
            joints: Vec::with_capacity(count * 2 * n),
            count,
            n,
            dt,
            elapsed: 0,
        };
        batch.reset()?;
        Ok(batch)
    }
    pub fn name(&self) -> &str {
        &self.device.name
    }
    pub fn shape(&self) -> (usize, usize) {
        (self.count, self.n)
    }
    pub fn elapsed(&self) -> u64 {
        self.elapsed
    }
    pub fn full_width(&self) -> usize {
        self.device.stride as usize
    }
    pub fn reset(&mut self) -> ResultD<()> {
        self.device.reset(&self.home)?;
        self.joints.clear();
        for row in self.home.chunks_exact(self.full_width()) {
            self.joints.extend_from_slice(&row[..2 * self.n]);
        }
        self.elapsed = 0;
        Ok(())
    }
    pub fn joints(&self, lane: usize) -> (&[f64], &[f64]) {
        self.joints[lane * 2 * self.n..(lane + 1) * 2 * self.n].split_at(self.n)
    }
    fn advance(&mut self, actions: &[Vec<f64>], steps: usize, compact: bool) -> ResultD<Vec<f64>> {
        if !(1..=512).contains(&steps)
            || actions.len() != self.count
            || (compact && self.n == 0)
            || actions
                .iter()
                .any(|u| u.len() != self.n || !u.iter().all(|v| v.is_finite()))
        {
            return Err("invalid CUDA actions or step count".into());
        }
        let next = self
            .elapsed
            .checked_add(steps as u64)
            .ok_or("tick overflow")?;
        let mut commands = vec![0.; self.count * (2 * self.n + 1)];
        for (i, u) in actions.iter().enumerate() {
            commands[2 * i * self.n..(2 * i + 1) * self.n].copy_from_slice(u);
        }
        let _guard = self.device.enter()?;
        let mut out = self.device.step_inner(
            &commands,
            self.count as u32,
            self.n as u32,
            steps as u32,
            self.dt,
            compact,
        )?;
        if compact {
            self.joints = std::mem::take(&mut out)
        } else {
            self.joints.clear();
            for row in out.chunks_exact(self.full_width()) {
                self.joints.extend_from_slice(&row[..2 * self.n])
            }
        }
        self.elapsed = next;
        Ok(out)
    }
    pub fn step_joints(&mut self, actions: &[Vec<f64>], steps: usize) -> ResultD<()> {
        self.advance(actions, steps, true).map(drop)
    }
    /// Per-lane rows in World::sync_device format. Each row describes the
    /// terminal state of the interval, not the integral of contact impulses.
    pub fn step_full(&mut self, actions: &[Vec<f64>], steps: usize) -> ResultD<Vec<f64>> {
        self.advance(actions, steps, false)
    }
}

#[cfg(feature = "research")]
impl emb_agent::tracking::Batch for ContactBatch {
    fn shape(&self) -> (usize, usize) {
        self.shape()
    }
    fn joints(&self, i: usize) -> (&[f64], &[f64]) {
        self.joints(i)
    }
    fn advance(&mut self, u: &[Vec<f64>], steps: usize) -> ResultD<()> {
        self.step_joints(u, steps)
    }
}
