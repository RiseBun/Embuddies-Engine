//! Stage edits on a separate spec. No raw Rust struct overlays.
use super::*;
type P = *mut c_void;
extern "C" {
    fn emb_move(b: P, xyz: *const f64);
}
// The narrow C file API in 3.3.1 cannot open every Windows path. For
// self-contained scenes, use the OS path API and parse UTF-8 in memory.
fn inline_xml(path: &Path) -> Result<CString, String> {
    let xml = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    if xml.split_whitespace().collect::<String>().contains("file=") {
        return Err("external assets require an ASCII model directory on Windows".into());
    }
    CString::new(xml).map_err(|e| e.to_string())
}
impl MujocoRuntime {
    pub(super) fn compile_inline(&self, path: &Path) -> Result<P, String> {
        let xml = inline_xml(path)?;
        let mut err = [0i8; 1024];
        unsafe {
            type Parse = unsafe extern "C" fn(*const c_char, P, *mut i8, i32) -> P;
            type Compile = unsafe extern "C" fn(P, P) -> P;
            type Error = unsafe extern "C" fn(P) -> *const c_char;
            type Delete = unsafe extern "C" fn(P);
            let parse = self
                .lib
                .get::<Parse>(b"mj_parseXMLString")
                .map_err(|e| e.to_string())?;
            let compile = self
                .lib
                .get::<Compile>(b"mj_compile")
                .map_err(|e| e.to_string())?;
            let delete = self
                .lib
                .get::<Delete>(b"mj_deleteSpec")
                .map_err(|e| e.to_string())?;
            let error = self
                .lib
                .get::<Error>(b"mjs_getError")
                .map_err(|e| e.to_string())?;
            let spec = parse(xml.as_ptr(), std::ptr::null_mut(), err.as_mut_ptr(), 1024);
            if spec.is_null() {
                return Err(CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned());
            }
            let model = compile(spec, std::ptr::null_mut());
            let res = if model.is_null() {
                let message = error(spec);
                if message.is_null() {
                    Err("MuJoCo compile failed".into())
                } else {
                    Err(CStr::from_ptr(message).to_string_lossy().into_owned())
                }
            } else {
                Ok(model)
            };
            delete(spec);
            res
        }
    }
    pub fn relocate(&self, path: &str, edits: Vec<(String, [f64; 3])>) -> Result<String, String> {
        let inline = cfg!(windows) && !path.is_ascii();
        let c = if inline {
            inline_xml(Path::new(path))?
        } else {
            CString::new(path).map_err(|e| e.to_string())?
        };
        let mut err = [0i8; 1024];
        unsafe {
            macro_rules! symbol{($n:literal,($($a:ty),*) -> $ret:ty)=>{self.lib.get::<unsafe extern "C" fn($($a),*) -> $ret>(concat!($n,"\0").as_bytes()).map_err(|e|e.to_string())?}}
            let parse = if inline {
                symbol!("mj_parseXMLString",( *const c_char,P,*mut i8,i32) -> P)
            } else {
                symbol!("mj_parseXML",( *const c_char,P,*mut i8,i32) -> P)
            };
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
