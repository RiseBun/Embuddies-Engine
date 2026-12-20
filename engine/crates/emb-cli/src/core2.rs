use emb_core2::support::{Joints, Layout};
use serde_json::{json, Value};
use std::io::{self, BufRead};
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    for line in io::stdin().lock().lines() {
        let mut x: Value = serde_json::from_str(&line?)?;
        let mut sensors: Vec<(String, usize)> = vec![];
        if let Some(xml) = x.get("xml") {
            if x.get("model").is_some() || x["op"] != "step" {
                return Err("use XML only with step and without model".into());
            }
            let mut compiled =
                emb_world::mjcf::compile_core2(xml.as_str().ok_or("expected XML string")?)?;
            sensors = serde_json::from_value(compiled["sensors"].take())?;
            x["model"] = compiled["model"].take();
        }
        let result = match x["op"].as_str() {
            Some("step" | "smooth") => {
                use emb_core2::step::Model;
                let m = Model::new(serde_json::from_value(x["model"].clone())?)?;
                let mut d = m.reset();
                if let Some(q) = x.get("qpos") {
                    d.q = serde_json::from_value(q.clone())?
                }
                if let Some(v) = x.get("qvel") {
                    d.v = serde_json::from_value(v.clone())?
                }
                let jac = if let Some(body) = x.get("probe_body") {
                    m.jacobian(
                        &d.q,
                        serde_json::from_value(body.clone())?,
                        serde_json::from_value(x["point"].clone())?,
                    )?
                } else {
                    vec![]
                };
                if x["op"] == "smooth" {
                    let z = m.smooth(&d)?;
                    println!(
                        "{}",
                        json!({"xpos":z.xpos,"xquat":z.xquat,"mass":z.mass,"bias":z.bias,"cdof":z.cdof,"com":z.com,"jac":jac})
                    );
                    continue;
                }
                let actions: Vec<Vec<f64>> = serde_json::from_value(x["forces"].clone())?;
                if let Some(a) = x.get("act") {
                    d.act = serde_json::from_value(a.clone())?
                }
                let controls: Vec<Vec<f64>> = if let Some(c) = x.get("controls") {
                    serde_json::from_value(c.clone())?
                } else {
                    vec![vec![]; actions.len()]
                };
                if controls.len() != actions.len() {
                    return Err("controls length".into());
                }
                d.ctrl = controls.first().ok_or("empty controls")?.clone();
                let mut activations = vec![];
                let initial = m.forward(&d, actions.first().ok_or("empty forces")?)?;
                let mut states = vec![];
                let mut readings: Vec<Vec<f64>> = vec![];
                for (force, ctrl) in actions.iter().zip(controls) {
                    d.ctrl = ctrl;
                    if !sensors.is_empty() {
                        readings.push(
                            sensors
                                .iter()
                                .map(|(tag, i)| if tag == "jointpos" { d.q[*i] } else { d.v[*i] })
                                .collect(),
                        )
                    }
                    m.step(&mut d, force)?;
                    if !d.act.is_empty() {
                        activations.push(d.act.clone())
                    }
                    states.push(json!([d.time, d.q, d.v]));
                }
                json!({"jac":jac,"xpos":initial.xpos,"xquat":initial.xquat,"mass":initial.mass,
                "bias":initial.bias,"passive":initial.passive,"acc":initial.acc,"contacts":initial.contacts,
                "actuator":initial.actuator,"drive_force":initial.drive_force,"activations":activations,"sensors":readings,"constraint":initial.constraint,"cdof":initial.cdof,"com":initial.com,"states":states})
            }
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
            _ => return Err("expected state position or step operation".into()),
        };
        println!("{result}");
    }
    Ok(())
}

pub(super) fn experiment(data: &Value) -> Result<Value, Box<dyn std::error::Error>> {
    let xml = data["xml"].as_str().ok_or("expected xml")?;
    let steps = data["steps"]
        .as_u64()
        .filter(|x| (1..=2048).contains(x))
        .ok_or("expected 1 to 2048 steps")? as usize;
    let mut compiled = emb_world::mjcf::compile_core2(xml)?;
    let model = &compiled["model"];
    let len = |key: &str| model[key].as_array().map_or(0, Vec::len);
    if len("joints") > 16
        || len("bodies") > 32
        || len("drives") > 32
        || compiled["sensors"].as_array().is_some_and(|s| s.len() > 32)
    {
        return Err("Studio experiment exceeds limits".into());
    }
    let sensors: Vec<(String, usize)> = serde_json::from_value(compiled["sensors"].take())?;
    let m = emb_core2::step::Model::new(serde_json::from_value(compiled["model"].take())?)?;
    let mut d = m.reset();
    d.ctrl = serde_json::from_value(data["control"].clone())?;
    let force = vec![0.; d.v.len()];
    let mut states = vec![];
    let mut readings = vec![];
    for _ in 0..steps {
        let values: Vec<_> = sensors
            .iter()
            .map(|(tag, i)| if tag == "jointpos" { d.q[*i] } else { d.v[*i] })
            .collect();
        readings.push(json!([d.time, values]));
        m.step(&mut d, &force)?;
        states.push(json!([d.time, d.q, d.v]));
    }
    Ok(json!({"states":states,"sensors":readings,"channels":sensors}))
}
