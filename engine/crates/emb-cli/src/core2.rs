use emb_core2::support::{Joints, Layout};
use serde_json::{json, Value};
use std::io::{self, BufRead};
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    for line in io::stdin().lock().lines() {
        let x: Value = serde_json::from_str(&line?)?;
        let result = match x["op"].as_str() {
            Some("state") => {
                let model = Layout::new(serde_json::from_value(x["dimensions"].clone())?)?;
                let spec: u32 = serde_json::from_value(x["mask"].clone())?;
                let mut full: Vec<f64> = serde_json::from_value(x["full"].clone())?;
                let n = model.state_size(spec)?;
                if let Some(input) = x.get("set") {
                    let input: Vec<f64> = serde_json::from_value(input.clone())?;
                    model.set_state(&mut full, spec, &input)?;
                }
                if full.len() < n {
                    return Err("state length mismatch".into());
                }
                let mut packed = vec![0.; n];
                model.get_state(&full, spec, &mut packed)?;
                json!({"size":n,"state":packed,"full":full})
            }
            Some("position") => {
                let types: Vec<i32> = serde_json::from_value(x["types"].clone())?;
                let joints = Joints::new(&types)?;
                let mut q: Vec<f64> = serde_json::from_value(x["qpos"].clone())?;
                let v: Vec<f64> = serde_json::from_value(x["qvel"].clone())?;
                let dt = x["dt"].as_f64().ok_or("missing dt")?;
                let mut p = q.clone();
                joints.integrate_pos(&mut p, &v, dt)?;
                joints.normalize_quat(&mut q)?;
                let diff = joints.differentiate_pos(&q, &p, dt)?;
                json!({"normalized":q,"integrated":p,"velocity":diff})
            }
            _ => return Err("expected state or position operation".into()),
        };
        println!("{result}");
    }
    Ok(())
}
