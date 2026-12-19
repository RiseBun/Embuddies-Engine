//! Stage edits on a separate spec. No raw Rust struct overlays.
use super::*;
type P = *mut c_void;
extern "C" {
    fn emb_move(b: P, xyz: *const f64);
}
impl MujocoRuntime {
    pub fn relocate(&self, path: &str, edits: Vec<(String, [f64; 3])>) -> Result<String, String> {
        let c = CString::new(path).map_err(|e| e.to_string())?;
        let mut err = [0i8; 1024];
        unsafe {
            macro_rules! symbol{($n:literal,($($a:ty),*) -> $ret:ty)=>{self.lib.get::<unsafe extern "C" fn($($a),*) -> $ret>(concat!($n,"\0").as_bytes()).map_err(|e|e.to_string())?}}
            let parse = symbol!("mj_parseXML",( *const c_char,P,*mut i8,i32) -> P);
            let find = symbol!("mjs_findBody",(P,*const c_char) -> P);
            let compile = symbol!("mj_compile",(P,P) -> P);
            let save = symbol!("mj_saveXMLString",(P,*mut i8,i32,*mut i8,i32) -> i32);
            let drop_spec = symbol!("mj_deleteSpec",(P) -> ());
            let drop_model = symbol!("mj_deleteModel",(P) -> ());
            let spec = parse(c.as_ptr(), std::ptr::null_mut(), err.as_mut_ptr(), 1024);
            if spec.is_null() {
                return Err("cannot parse model".into());
            }
            let result = (|| {
                for (name, pos) in edits {
                    let key = CString::new(name).map_err(|e| e.to_string())?;
                    let body = find(spec, key.as_ptr());
                    if body.is_null() || pos.iter().any(|x| !x.is_finite()) {
                        return Err("missing body or invalid position".into());
                    }
                    emb_move(body, pos.as_ptr());
                }
                let model = compile(spec, std::ptr::null_mut());
                if model.is_null() {
                    return Err("candidate rejected by mj_compile".into());
                }
                drop_model(model);
                let mut xml = vec![0i8; 65536];
                loop {
                    let rc = save(
                        spec,
                        xml.as_mut_ptr(),
                        xml.len() as i32,
                        err.as_mut_ptr(),
                        1024,
                    );
                    if rc == 0 {
                        return Ok(CStr::from_ptr(xml.as_ptr()).to_string_lossy().into_owned());
                    }
                    if rc < 0 || rc > 128 * 1024 * 1024 || rc < xml.len() as i32 {
                        return Err("mjSpec serialization failed".into());
                    }
                    xml.resize(rc as usize + 1, 0);
                }
            })();
            drop_spec(spec);
            result
        }
    }
}
