//! Native CUDA context and camera. No interpreter, CUDA SDK or simulator at runtime.
pub mod core2;
#[cfg(feature = "research")]
pub mod learner;
pub mod physics;
pub mod sequence;
use libloading::Library;
use std::{
    ffi::{c_void, CString},
    ptr::{null, null_mut},
    sync::Arc,
};
const CORE2_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/core2.ptx"));
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/device.ptx"));
pub const COMPILED: bool = !PTX.is_empty();
type Handle = *mut c_void;
type Pointer = u64;
type ResultD<T> = Result<T, String>;

macro_rules! driver {
    ($($name:ident($($arg:ty),*)),* $(,)?)=>{
        #[allow(non_snake_case)]
        pub struct Api{_driver:Library,$(pub $name:unsafe extern "system" fn($($arg),*)->i32,)*}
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
    pub fn check(&self, code: i32, op: &str) -> ResultD<()> {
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
pub struct Guard(Arc<Api>, std::marker::PhantomData<*mut ()>);
impl Drop for Guard {
    fn drop(&mut self) {
        unsafe {
            (self.0.cuCtxPopCurrent_v2)(&mut null_mut());
        }
    }
}
pub struct Context {
    api: Arc<Api>,
    ordinal: i32,
    ctx: Handle,
    module: Handle,
    function: Handle,
    name: String,
    buffers: [Pointer; 12],
}
// SAFETY: exclusively owned driver handles may transfer between threads.
// All accesses push the retained context. Rendering is serialized by the camera lock.
unsafe impl Send for Context {}
impl Context {
    pub fn enter(&self) -> ResultD<Guard> {
        unsafe {
            self.api
                .check((self.api.cuCtxPushCurrent_v2)(self.ctx), "push context")?;
        }
        Ok(Guard(self.api.clone(), std::marker::PhantomData))
    }
    pub fn new(ordinal: i32, kernel: &std::ffi::CStr) -> ResultD<Self> {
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
                buffers: [0; 12],
            };
            let _guard = gpu.enter()?;
            let code = CString::new(if kernel == c"core2_rollout" {
                CORE2_PTX
            } else {
                PTX
            })
            .map_err(|e| e.to_string())?;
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
    pub fn api(&self) -> Arc<Api> {
        self.api.clone()
    }
    pub fn module(&self) -> *mut c_void {
        self.module
    }
    pub fn function(&self) -> *mut c_void {
        self.function
    }
    pub fn name(&self) -> &str {
        &self.name
    }
}
impl Drop for Context {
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

use emb_dynamics::camera::{gpu, visual::Rig, Image};
struct Renderer {
    device: Context,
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
    fn capture(
        &mut self,
        frame: &[f64],
        rig: Option<&Arc<Rig>>,
        batch: u32,
        rgb_only: bool,
    ) -> ResultD<Image> {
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
            let skip = if rgb_only { 18 * count } else { 0 };
            let mut output = vec![0u8; 21 * count - skip];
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
                (api.cuMemcpyDtoH_v2)(
                    output.as_mut_ptr().cast(),
                    d.buffers[2] + skip as u64,
                    output.len(),
                ),
                "read camera planes",
            )?;
            if rgb_only {
                return Ok(Image {
                    rgb: output,
                    ..Image::default()
                });
            }
            Ok(Image {
                depth: output[..count * 4].to_vec(),
                normals: output[count * 4..count * 16].to_vec(),
                ids: output[count * 16..count * 18].to_vec(),
                rgb: output[count * 18..].to_vec(),
            })
        }
    }
}

use emb_dynamics::{camera::Camera, contact::World};
pub struct CudaCamera(std::sync::Mutex<Renderer>);
impl CudaCamera {
    pub fn new(ordinal: i32) -> ResultD<Self> {
        let device = Context::new(ordinal, c"camera_pixel")?;
        Ok(Self(std::sync::Mutex::new(Renderer {
            device,
            capacity: [0; 3],
            rig: None,
            geometry_words: 0,
            uploads: 0,
        })))
    }
    pub fn stats(&self) -> ResultD<(String, u64, usize)> {
        let r = self.0.lock().map_err(|_| "camera lock poisoned")?;
        Ok((r.device.name.clone(), r.uploads, r.capacity.iter().sum()))
    }
    /// Only camera-validated frames cross the driver boundary. The optional
    /// batch contains joint and free-body poses, never raw device addresses.
    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        &self,
        camera: &Camera,
        world: &World,
        colors: &[[f64; 3]],
        materials: Option<&[[f64; 2]]>,
        samples: usize,
        rig: Option<&Arc<Rig>>,
        poses: Option<&[Vec<f64>]>,
        rgb_only: bool,
    ) -> ResultD<Image> {
        let n = poses.map_or(1, |p| p.len());
        if n == 0
            || n > 256
            || n.saturating_mul(camera.width).saturating_mul(camera.height) > 4194304
        {
            return Err("invalid camera batch".into());
        }
        let encode =
            |w: &World| camera.gpu_frame(w, colors, materials, samples, rig.map(Arc::as_ref));
        let frame = if let Some(rows) = poses {
            let mut views = Vec::new();
            let mut stride = None;
            for q in rows {
                let view = encode(&world.replay(q)?)?;
                if stride.is_some_and(|s| s != view.len()) || views.len() + view.len() > 16_777_216
                {
                    return Err("incompatible or oversized camera batch".into());
                }
                stride = Some(view.len());
                views.extend(view)
            }
            views
        } else {
            encode(world)?
        };
        // High quality resolve uses normals, depth and IDs from the same rays.
        let resolve = materials.is_some() && samples >= 10;
        let mut image = self.0.lock().map_err(|_| "camera lock poisoned")?.capture(
            &frame,
            rig,
            n as u32,
            rgb_only && !resolve,
        )?;
        if resolve {
            image.finish_studio(camera.width, camera.height);
        }
        if rgb_only {
            return Ok(Image {
                rgb: image.rgb,
                ..Image::default()
            });
        }
        Ok(image)
    }
}
