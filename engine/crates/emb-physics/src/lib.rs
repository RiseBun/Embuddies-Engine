use libloading::{Library, Symbol};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;

use sha2::{Digest, Sha256};
extern "C" {
    fn emb_spec(i: i32) -> u32;
    fn emb_dt(m: *const c_void) -> f64;
}
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub version: i32,
    pub model: [u8; 32],
    pub state: Vec<f64>,
}
impl Snapshot {
    pub fn len(&self) -> usize {
        self.state.len()
    }
    pub fn is_empty(&self) -> bool {
        self.state.is_empty()
    }
}
type FnVersion = unsafe extern "C" fn() -> c_int;
type FnLoadXml =
    unsafe extern "C" fn(*const c_char, *const c_void, *mut c_char, c_int) -> *mut c_void;
type FnMakeData = unsafe extern "C" fn(*const c_void) -> *mut c_void;
type FnStep = unsafe extern "C" fn(*const c_void, *mut c_void);
type FnDeleteData = unsafe extern "C" fn(*mut c_void);
type FnDeleteModel = unsafe extern "C" fn(*mut c_void);
type FnStateSize = unsafe extern "C" fn(*const c_void, u32) -> c_int;
type FnGetState = unsafe extern "C" fn(*const c_void, *const c_void, *mut f64, u32);
type FnSetState = unsafe extern "C" fn(*const c_void, *mut c_void, *const f64, u32);

pub struct MujocoRuntime {
    lib: Library,
}

impl MujocoRuntime {
    pub fn load(lib_path: impl AsRef<Path>) -> Result<Self, String> {
        let lib = unsafe { Library::new(lib_path.as_ref()) }.map_err(|e| e.to_string())?;
        let version = unsafe {
            lib.get::<FnVersion>(b"mj_version")
                .map_err(|e| e.to_string())?()
        };
        if version != 331 {
            return Err(format!("expected MuJoCo 331, found {version}"));
        }
        let mut probe = 0.0f64;
        unsafe {
            lib.get::<unsafe extern "C" fn(*mut c_void, *const f64, i32)>(b"mju_d2n")
                .map_err(|e| e.to_string())?((&mut probe as *mut f64).cast(), &1.25, 1)
        };
        if probe != 1.25 {
            return Err("requires double precision".into());
        }
        Ok(Self { lib })
    }

    pub fn version(&self) -> i32 {
        unsafe {
            let f: Symbol<FnVersion> = self.lib.get(b"mj_version\0").expect("mj_version");
            f()
        }
    }

    pub fn load_xml(&self, xml_path: impl AsRef<Path>) -> Result<MujocoSim<'_>, String> {
        let c_path = CString::new(xml_path.as_ref().to_string_lossy().as_bytes())
            .map_err(|e| e.to_string())?;
        let mut err_buf = vec![0i8; 1024];
        let model = if cfg!(windows) && !xml_path.as_ref().to_string_lossy().is_ascii() {
            self.compile_inline(xml_path.as_ref())?
        } else {
            unsafe {
                let f: Symbol<FnLoadXml> =
                    self.lib.get(b"mj_loadXML\0").map_err(|e| e.to_string())?;
                f(
                    c_path.as_ptr(),
                    std::ptr::null(),
                    err_buf.as_mut_ptr() as *mut c_char,
                    err_buf.len() as c_int,
                )
            }
        };
        if model.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            return Err(format!("mj_loadXML failed: {msg}"));
        }
        let data = unsafe {
            let f: Symbol<FnMakeData> =
                self.lib.get(b"mj_makeData\0").map_err(|e| e.to_string())?;
            f(model)
        };
        if data.is_null() {
            return Err("mj_makeData returned null".to_string());
        }
        let mut sim = MujocoSim {
            rt: self,
            model,
            data,
            nq: 0,
            nv: 0,
            nu: 0,
            fingerprint: [0; 32],
        };
        sim.nq = sim.state_size(1);
        sim.nv = sim.state_size(2);
        sim.nu = sim.state_size(3);
        unsafe {
            let n = self
                .lib
                .get::<unsafe extern "C" fn(*const c_void) -> i32>(b"mj_sizeModel")
                .map_err(|e| e.to_string())?(model);
            if n <= 0 {
                return Err("invalid model size".into());
            }
            let mut bytes = vec![0u8; n as usize];
            self.lib
                .get::<unsafe extern "C" fn(*const c_void, *const c_char, *mut c_void, i32)>(
                    b"mj_saveModel",
                )
                .map_err(|e| e.to_string())?(
                model, std::ptr::null(), bytes.as_mut_ptr().cast(), n
            );
            sim.fingerprint = Sha256::digest(bytes).into();
        }
        Ok(sim)
    }
}

pub struct MujocoSim<'a> {
    rt: &'a MujocoRuntime,
    model: *mut c_void,
    data: *mut c_void,
    pub nq: usize,
    fingerprint: [u8; 32],
    pub nv: usize,
    pub nu: usize,
}

impl<'a> MujocoSim<'a> {
    pub fn step(&mut self) {
        unsafe {
            let f: Symbol<FnStep> = self.rt.lib.get(b"mj_step\0").expect("mj_step");
            f(self.model, self.data);
        }
    }

    fn state_size(&self, spec: u32) -> usize {
        unsafe {
            let f: Symbol<FnStateSize> = self.rt.lib.get(b"mj_stateSize\0").expect("mj_stateSize");
            f(self.model, emb_spec(spec as i32)) as usize
        }
    }

    fn get_state(&self, spec: u32) -> Vec<f64> {
        let n = self.state_size(spec);
        let mut buf = vec![0.0f64; n];
        unsafe {
            let f: Symbol<FnGetState> = self.rt.lib.get(b"mj_getState\0").expect("mj_getState");
            f(
                self.model,
                self.data,
                buf.as_mut_ptr(),
                emb_spec(spec as i32),
            );
        }
        buf
    }

    fn set_state(&mut self, spec: u32, buf: &[f64]) -> Result<(), String> {
        if buf.len() != self.state_size(spec) || buf.iter().any(|x| !x.is_finite()) {
            return Err("invalid state dimension or value".into());
        }
        unsafe {
            let f: Symbol<FnSetState> = self.rt.lib.get(b"mj_setState\0").expect("mj_setState");
            f(self.model, self.data, buf.as_ptr(), emb_spec(spec as i32));
            Ok(())
        }
    }

    pub fn time(&self) -> f64 {
        self.get_state(0)[0]
    }
    pub fn timestep(&self) -> f64 {
        unsafe { emb_dt(self.model) }
    }
    pub fn qpos(&self) -> Vec<f64> {
        self.get_state(1)
    }
    pub fn qvel(&self) -> Vec<f64> {
        self.get_state(2)
    }
    pub fn set_ctrl(&mut self, c: &[f64]) -> Result<(), String> {
        self.set_state(3, c)
    }
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            model: self.fingerprint,
            version: self.rt.version(),
            state: self.get_state(4),
        }
    }
    pub fn restore(&mut self, s: &Snapshot) -> Result<(), String> {
        if s.version != 331 || s.model != self.fingerprint {
            return Err("incompatible snapshot".into());
        }
        self.set_state(4, &s.state)?;
        unsafe {
            self.rt
                .lib
                .get::<FnStep>(b"mj_forward")
                .map_err(|e| e.to_string())?(self.model, self.data);
        }
        self.set_state(4, &s.state)
    }
}
impl<'a> Drop for MujocoSim<'a> {
    fn drop(&mut self) {
        unsafe {
            if let Ok(f) = self.rt.lib.get::<FnDeleteData>(b"mj_deleteData\0") {
                f(self.data);
            }
            if let Ok(f) = self.rt.lib.get::<FnDeleteModel>(b"mj_deleteModel\0") {
                f(self.model);
            }
        }
    }
}
impl MujocoSim<'_> {
    pub fn ctrl_limits(&self) -> Vec<[f64; 2]> {
        extern "C" {
            fn emb_bounds(m: *const c_void, i: i32, out: *mut f64);
        }
        (0..self.nu)
            .map(|i| {
                let mut a = [0.; 2];
                unsafe { emb_bounds(self.model, i as i32, a.as_mut_ptr()) };
                a
            })
            .collect()
    }
}
mod spec;

impl MujocoSim<'_> {
    pub fn keyframe(&mut self, index: usize) -> Result<(), String> {
        extern "C" {
            fn emb_key_count(model: *const c_void) -> c_int;
        }
        type ResetKey = unsafe extern "C" fn(*const c_void, *mut c_void, c_int);
        unsafe {
            if index >= emb_key_count(self.model) as usize {
                return Err("unknown keyframe".into());
            }
            let reset = self
                .rt
                .lib
                .get::<ResetKey>(b"mj_resetDataKeyframe")
                .map_err(|e| e.to_string())?;
            let forward = self
                .rt
                .lib
                .get::<FnStep>(b"mj_forward")
                .map_err(|e| e.to_string())?;
            reset(self.model, self.data, index as i32);
            forward(self.model, self.data);
        }
        Ok(())
    }

    /// Sum contact normal forces between pairs of rigid bodies for one solver step.
    pub fn accumulate_normal(
        &self,
        totals: &mut std::collections::BTreeMap<(i32, i32), f64>,
    ) -> Result<(), String> {
        extern "C" {
            fn emb_ncon(data: *const c_void) -> c_int;
            fn emb_contact_pair(
                m: *const c_void,
                d: *const c_void,
                i: c_int,
                pair: *mut c_int,
            ) -> c_int;
        }
        type ContactForce = unsafe extern "C" fn(*const c_void, *const c_void, c_int, *mut f64);
        unsafe {
            let force = self
                .rt
                .lib
                .get::<ContactForce>(b"mj_contactForce")
                .map_err(|e| e.to_string())?;
            for i in 0..emb_ncon(self.data) {
                let mut pair = [0; 2];
                if emb_contact_pair(self.model, self.data, i, pair.as_mut_ptr()) == 0 {
                    continue;
                }
                let mut wrench = [0.; 6];
                force(self.model, self.data, i, wrench.as_mut_ptr());
                if !wrench[0].is_finite() {
                    return Err("invalid contact force".into());
                }
                if wrench[0] > 0. {
                    pair.sort_unstable();
                    *totals.entry((pair[0], pair[1])).or_default() += wrench[0];
                }
            }
        }
        Ok(())
    }
}
