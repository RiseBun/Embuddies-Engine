use emb_core2::support::{Joints, Layout};
use serde_json::{json, Value};
use std::io::{self, BufRead};
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    for line in io::stdin().lock().lines() {
        let mut x: Value = serde_json::from_str(&line?)?;
        let mut sensors: Vec<(String, usize)> = vec![];
        if x.get("xml").is_some() || x.get("file").is_some() {
            if x.get("model").is_some() || !matches!(x["op"].as_str(), Some("step" | "rollout")) {
                return Err("use XML only with step or rollout and without model".into());
            }
            let mut compiled = match (x.get("xml"), x.get("file")) {
                (Some(xml), None) => {
                    emb_world::mjcf::compile_core2(xml.as_str().ok_or("expected XML string")?)?
                }
                (None, Some(path)) => emb_world::mjcf::compile_core2_file(std::path::Path::new(
                    path.as_str().ok_or("expected path")?,
                ))?,
                _ => return Err("use either file or xml".into()),
            };
            sensors = serde_json::from_value(compiled["sensors"].take())?;
            x["model"] = compiled["model"].take();
        }
        let result = match x["op"].as_str() {
            Some("rollout") => rollout(&x)?,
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
    let visuals = compiled["visuals"].take();
    let bodies = compiled["model"]["bodies"].clone();
    let dt = compiled["model"]["dt"].as_f64().ok_or("missing dt")?;
    let m = emb_core2::step::Model::new(serde_json::from_value(compiled["model"].take())?)?;
    let d = m.reset();
    let n = d.q.len();
    let u = d.ctrl.len();
    let control: Vec<f64> = serde_json::from_value(data["control"].clone())?;
    if control.len() != u {
        return Err("control count must equal actuator count".into());
    }
    let worlds: usize = match data.get("worlds") {
        None => 1,
        Some(x) => serde_json::from_value(x.clone())?,
    };
    if !(1..=1024).contains(&worlds) || worlds * steps * (n + u + 1) > 1_000_000 {
        return Err("Studio batch exceeds limits".into());
    }
    let lane: usize = match data.get("lane") {
        None => 0,
        Some(x) => serde_json::from_value(x.clone())?,
    };
    if lane >= worlds {
        return Err("invalid selected lane".into());
    }
    let device = match data.get("backend").and_then(Value::as_str).unwrap_or("cpu") {
        "cpu" => None,
        "cuda" => Some(
            data.get("device")
                .map(|d| serde_json::from_value(d.clone()))
                .transpose()?
                .unwrap_or(0i32),
        ),
        _ => return Err("unknown Core 2 backend".into()),
    };
    let mut initial = d.q.clone();
    initial.extend(&d.v);
    let spread = data.get("spread").and_then(Value::as_f64).unwrap_or(0.);
    let mut commands = vec![];
    for i in 0..worlds {
        let factor = if worlds == 1 {
            1.
        } else {
            1. + spread * (2. * i as f64 / (worlds - 1) as f64 - 1.)
        };
        commands.extend(std::iter::repeat_n(0., n));
        commands.extend(control.iter().map(|x| factor * x));
    }
    let (buffer, name) = emb_cuda::core2::rollout(
        &m.pack()?,
        &initial.repeat(worlds),
        &commands.repeat(steps),
        worlds,
        device,
    )?;
    let frame = |t: usize, w: usize| {
        let j = (t * worlds + w) * 2 * n;
        &buffer[j..j + 2 * n]
    };
    let mut states = vec![];
    let mut readings = vec![];
    let mut poses = vec![];
    for i in 0..steps {
        let before = frame(i, lane);
        let after = frame(i + 1, lane);
        let values: Vec<_> = sensors
            .iter()
            .map(|(tag, j)| before[if tag == "jointpos" { *j } else { n + *j }])
            .collect();
        readings.push(json!([i as f64 * dt, values]));
        states.push(json!([(i + 1) as f64 * dt, &after[..n], &after[n..]]));
        poses.push(m.body_poses(&after[..n])?);
    }
    let ends: Vec<_> = (0..worlds).map(|i| frame(steps, i)).collect();
    Ok(
        json!({"engine":"core2","backend":if device.is_some(){"cuda"}else{"cpu"},"device":name,"worlds":worlds,"lane":lane,"final_states":ends,"states":states,"sensors":readings,"channels":sensors,"bodies":bodies,"poses":poses,"visuals":visuals}),
    )
}
fn rollout(x: &Value) -> Result<Value, Box<dyn std::error::Error>> {
    let model = emb_core2::step::Model::new(serde_json::from_value(x["model"].clone())?)?;
    let packed = model.pack()?;
    let (n, u) = packed.dims();
    let device = match x["backend"].as_str() {
        Some("cuda") => Some(serde_json::from_value(x["device"].clone())?),
        Some("cpu") => None,
        _ => return Err("specify cpu or cuda backend".into()),
    };
    let lanes = x["lanes"].as_array().ok_or("expected lanes")?;
    let worlds = lanes.len();
    if !(1..=4096).contains(&worlds) {
        return Err("invalid lane count".into());
    }
    let steps = lanes[0]["commands"]
        .as_array()
        .ok_or("missing commands")?
        .len();
    if !(1..=16384).contains(&steps) || steps * worlds * (2 * n).max(n + u) > 2_000_000 {
        return Err("invalid JSON batch size".into());
    }
    let mut initial = vec![];
    let mut commands = vec![0.; steps * worlds * (n + u)];
    for (i, lane) in lanes.iter().enumerate() {
        let state: Vec<f64> = serde_json::from_value(lane["state"].clone())?;
        if state.len() != 2 * n {
            return Err("expected q followed by v".into());
        }
        initial.extend(state);
        let actions: Vec<Vec<f64>> = serde_json::from_value(lane["commands"].clone())?;
        if actions.len() != steps {
            return Err("unequal step count".into());
        }
        for (k, row) in actions.iter().enumerate() {
            if row.len() != n + u {
                return Err("expected forces followed by controls".into());
            }
            let j = (k * worlds + i) * (n + u);
            commands[j..j + n + u].copy_from_slice(row)
        }
    }
    let (out, name) = emb_cuda::core2::rollout(&packed, &initial, &commands, worlds, device)?;
    Ok(
        json!({"engine":"core2","backend":x["backend"],"device":name,"worlds":worlds,"steps":steps,"shape":[steps+1,worlds,2*n],"trajectory":out}),
    )
}
