//! Bounded staging of live frames. Each entry is encoded before the next
//! physics update. No reconstruction from positions or new world steps.
use super::{Arc, Camera, CudaCamera, Image, ResultD, Rig, World};
pub struct Sequence {
    gpu: Arc<CudaCamera>,
    rig: Option<Arc<Rig>>,
    frames: Vec<f64>,
    stride: usize,
    count: usize,
    dims: [usize; 2],
    resolve: bool,
    dispatches: usize,
}
impl Sequence {
    pub fn new(gpu: Arc<CudaCamera>, rig: Option<Arc<Rig>>) -> Self {
        Self {
            gpu,
            rig,
            frames: vec![],
            stride: 0,
            count: 0,
            dims: [0; 2],
            resolve: false,
            dispatches: 0,
        }
    }
    pub fn dispatches(&self) -> usize {
        self.dispatches
    }
    pub fn device(&self) -> ResultD<String> {
        Ok(self.gpu.stats()?.0)
    }
    /// Emit the previous group on a shape change or at the memory limit.
    /// Call flush at end of stream, including on early episode termination.
    pub fn push(
        &mut self,
        camera: &Camera,
        world: &World,
        colors: &[[f64; 3]],
        materials: Option<&[[f64; 2]]>,
        samples: usize,
    ) -> ResultD<Option<Image>> {
        let pixels = camera.width.saturating_mul(camera.height);
        if pixels > 4_194_304 {
            return Err("oversized sensor frame".into());
        }
        let view = camera.gpu_frame(world, colors, materials, samples, self.rig.as_deref())?;
        if view.len() > 16_777_216 {
            return Err("oversized sensor pose".into());
        }
        let dims = [camera.width, camera.height];
        let resolve = materials.is_some() && samples >= 10;
        let prev = if self.count > 0
            && (self.count >= 16
                || self.stride != view.len()
                || self.dims != dims
                || self.resolve != resolve
                || (self.count + 1) * pixels > 4_194_304
                || self.frames.len() + view.len() > 524_288)
        {
            self.flush()?
        } else {
            None
        };
        self.frames.extend_from_slice(&view);
        self.count += 1;
        self.stride = view.len();
        self.dims = dims;
        self.resolve = resolve;
        Ok(prev)
    }
    pub fn flush(&mut self) -> ResultD<Option<Image>> {
        if self.count == 0 {
            return Ok(None);
        }
        let mut image = self
            .gpu
            .0
            .lock()
            .map_err(|_| "camera lock poisoned")?
            .capture(&self.frames, self.rig.as_ref(), self.count as u32, false)?;
        if self.resolve {
            image.finish_studio(self.dims[0], self.dims[1]);
        }
        self.dispatches += 1;
        self.count = 0;
        self.frames.clear();
        Ok(Some(image))
    }
}
