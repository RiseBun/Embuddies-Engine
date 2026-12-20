//! One isolated trainer per local desktop. Only the main thread publishes a checkpoint.
use super::*;
use crate::ppo::{contract, digest, metric};
use emb_runtime::training;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread::JoinHandle;

struct Worker {
    stop: Arc<AtomicBool>,
    status: Arc<Mutex<Value>>,
    handle: JoinHandle<Result<Value, String>>,
}
#[derive(Default)]
pub(super) struct Lab {
    running: Option<Worker>,
    last: Value,
    package: Value,
    serial: u64,
}
fn decode(package: &Value, layout: &Layout) -> R<Driver> {
    let info = &package["report"];
    // Browser JSON serialization may shorten 1.0 to 1. Compare typed limits exactly.
    let mut received = info["contract"].clone();
    let limits: Vec<[f64; 2]> = serde_json::from_value(received["limits"].clone())?;
    let dt: f64 = serde_json::from_value(received["dt"].clone())?;
    received["limits"] = json!(limits);
    received["dt"] = json!(dt);
    if info["schema"] != "emb.studio.ppo.v1" || received != contract(layout) {
        return Err("policy requires matching joints, limits and timestep".into());
    }
    let hex = package["weights"].as_str().ok_or("expected hex weights")?;
    if !hex.is_ascii() || hex.len() % 2 != 0 || hex.len() > 900000 {
        return Err("invalid policy size".into());
    }
    let bytes = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16))
        .collect::<Result<Vec<_>, _>>()?;
    if digest(&bytes) != info["policy_sha256"] {
        return Err("policy checksum mismatch".into());
    }
    let policy = Policy::decode(&bytes)?;
    if !policy.residual() || policy.dof() != layout.joints.len() {
        return Err("policy dimensions mismatch".into());
    }
    Ok(Driver::Policy(policy, contract(layout)))
}
impl Lab {
    fn poll(&mut self) -> Value {
        if let Some(w) = &self.running {
            if !w.handle.is_finished() {
                let progress = w.status.lock().unwrap_or_else(|e| e.into_inner()).clone();
                return json!({"id":self.serial,"state":if w.stop.load(Ordering::Relaxed){"stopping"}else{"training"},"progress":progress});
            }
            let w = self.running.take().unwrap();
            let result = w.handle.join();
            self.last = if w.stop.load(Ordering::Relaxed) {
                json!({"state":"cancelled"})
            } else {
                match result {
                    Ok(Ok(pkg)) => {
                        self.package = pkg;
                        json!({"state":"ready"})
                    }
                    Ok(Err(e)) => json!({"state":"failed","error":e}),
                    Err(_) => json!({"state":"failed","error":"training worker failed"}),
                }
            }
        }
        json!({"id":self.serial,"state":self.last["state"].as_str().unwrap_or("idle"),"error":self.last["error"],"report":self.package["report"]})
    }
    fn start(&mut self, view: &View, v: &Value) -> R<Value> {
        self.poll();
        if self.running.is_some() {
            return Err("training already running".into());
        }
        let n: usize = serde_json::from_value(v["worlds"].clone())?;
        let rounds: usize = serde_json::from_value(v["updates"].clone())?;
        let seed: u64 = serde_json::from_value(v["seed"].clone())?;
        if !(2..=64).contains(&n) || !(1..=500).contains(&rounds) || seed > u32::MAX as u64 {
            return Err("invalid training budget".into());
        }
        let device = match v["device"].as_str() {
            Some("cpu") => None,
            Some("cuda") => Some(view.ordinal.unwrap_or(0)),
            _ => return Err("expected cpu or cuda".into()),
        };
        let scene = scene::compile(view.raw.as_bytes())?;
        let layout = Layout::read(&scene)?;
        if layout.joints.len() > 12 || !view.doc["task"]["goal"].is_array() {
            return Err("tracking requires a goal and 1 to 12 driven joints".into());
        }
        let scene_id = digest(view.raw.as_bytes());
        let workers = n
            .min(8)
            .min(std::thread::available_parallelism().map_or(1, usize::from));
        let status = Arc::new(Mutex::new(json!({"done":0,"total":rounds})));
        let stop = Arc::new(AtomicBool::new(false));
        let cancel = stop.clone();
        let progress = status.clone();
        let handle=std::thread::Builder::new().name("emb-tracking".into()).spawn(move||{
            let start=std::time::Instant::now();
            let result=training::train_configured(std::slice::from_ref(&scene),&scene,n,workers,rounds,seed,device,true,true,|row|{
                if cancel.load(Ordering::Relaxed){return Err("cancelled".into())}
                *progress.lock().unwrap_or_else(|e|e.into_inner())=json!({"done":row.number,"total":rounds,"held5":row.wins,"reward":row.reward});
                Ok(())
            })?;
            let weights:String=result.policy.iter().map(|b|format!("{b:02x}")).collect();
            let report=json!({"schema":"emb.studio.ppo.v1","contract":contract(&layout),"scene_sha256":scene_id,
                "policy_sha256":digest(&result.policy),"controller":"residual","goals":"screened",
                "worlds":n,"updates":rounds,"seed":seed,"workers":result.workers,"gpu":result.gpu,
                "horizon":HORIZON,"elapsed_s":start.elapsed().as_secs_f64(),
                "normal":[metric(&result.before[0]),metric(&result.after[0])],
                "stress":[metric(&result.before[1]),metric(&result.after[1])]});
            Ok(json!({"report":report,"weights":weights}))
        })?;
        self.serial += 1;
        self.running = Some(Worker {
            status,
            stop,
            handle,
        });
        Ok(self.poll())
    }
}
impl Studio {
    pub(super) fn lab_request(&mut self, op: &str, v: &Value) -> R<Value> {
        if !self.desktop_mode {
            return Err("requires desktop mode".into());
        }
        match op {
            "/lab" => Ok(self.lab.poll()),
            "/train" if matches!(self.driver, Driver::Desktop) => self.lab.start(&self.view, v),
            "/cancel" => {
                if v["id"] != self.lab.serial {
                    return Err("stale training id".into());
                }
                if let Some(w) = &self.lab.running {
                    w.stop.store(true, Ordering::Relaxed)
                }
                Ok(self.lab.poll())
            }
            "/checkpoint" => {
                self.lab.poll();
                if self.lab.package.is_null() {
                    return Err("no trained policy".into());
                }
                Ok(self.lab.package.clone())
            }
            "/control" => {
                self.lab.poll();
                let driver = match v["mode"].as_str() {
                    Some("servo") => Driver::Desktop,
                    Some("policy") => {
                        if self.lab.running.is_some() {
                            return Err("training still active".into());
                        }
                        let scene = scene::compile(self.view.raw.as_bytes())?;
                        let package = v.get("package").unwrap_or(&self.lab.package);
                        if v.get("package").is_none()
                            && v["sha"] != package["report"]["policy_sha256"]
                        {
                            return Err("policy changed".into());
                        }
                        decode(package, &Layout::read(&scene)?)?
                    }
                    _ => return Err("invalid control mode".into()),
                };
                let next = View::new(
                    self.view.raw.clone(),
                    &driver,
                    self.view.ordinal,
                    self.view.solver.as_ref(),
                )?;
                self.driver = driver;
                self.view = next;
                self.rev += 1;
                Ok(self.state(true))
            }
            _ => Err("unknown lab command".into()),
        }
    }
}
