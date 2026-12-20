//! Learn from completed native demonstrations. Teacher state, hidden body
//! coordinates and future impulses never enter the input vector.
use super::{hash, save, R};
use emb_agent::imitation::Phase;
use serde_json::{json, Value};
use std::{
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
};

type Sensor = (String, String);
type Sample = (Vec<f64>, Vec<f64>);
const USAGE: &str =
    "emb imitate RUN NEW_POLICY [--add RUN]... [--sensor BODY PART]... [--ridge 0.02]";

pub struct Model {
    axes: Value,
    joints: Vec<String>,
    sensors: Vec<Sensor>,
    dt: f64,
    pub stride: usize,
    pub phases: Vec<Phase>,
    pub digest: String,
}
fn layout(doc: &Value, joints: &[String]) -> R<Value> {
    let bodies = doc["bodies"].as_array().ok_or("missing bodies")?;
    let mut axes = vec![];
    for name in joints {
        let body = bodies
            .iter()
            .find(|b| b["id"] == *name)
            .ok_or("joint owner missing")?;
        let joint = &body["joint"];
        axes.push(json!([body["parent"], joint["type"], joint["axis"]]));
    }
    Ok(Value::Array(axes))
}
fn indices(labels: &[Sensor], sensors: &[Sensor]) -> R<Vec<usize>> {
    sensors
        .iter()
        .map(|s| {
            let mut hits = labels.iter().enumerate().filter(|(_, x)| *x == s);
            let index = hits.next().ok_or("imitation sensor absent")?.0;
            if hits.next().is_some() {
                return Err("ambiguous sensor".into());
            }
            Ok(index)
        })
        .collect()
}
fn features(r: &Value, n: usize, ids: &[usize], interval: f64) -> R<Vec<f64>> {
    let mut x = Vec::with_capacity(3 * (n + ids.len()));
    for key in ["qpos", "qvel"] {
        let data = r[key].as_array().ok_or("missing joint observations")?;
        for v in data.get(..n).ok_or("short joint observation")? {
            x.push(v.as_f64().ok_or("invalid joint observation")?);
        }
    }
    if r["tick"] == 0 {
        x.resize(3 * (n + ids.len()), 0.);
    } else {
        let u: Vec<f64> = serde_json::from_value(r["action"].clone())?;
        if u.len() != n {
            return Err("action width".into());
        }
        x.extend(u);
        for &i in ids {
            let impulse: [f64; 3] = serde_json::from_value(r["part_impulse"][i].clone())?;
            x.extend(impulse.map(|v| v / interval));
        }
    }
    Ok(x)
}
impl Model {
    pub fn load(dir: &Path) -> R<Self> {
        let bytes = fs::read(dir.join("policy.json"))?;
        let digest = hash(&bytes);
        let report: Value = serde_json::from_slice(&fs::read(dir.join("report.json"))?)?;
        if report["policy_sha256"] != digest {
            return Err("imitation checksum mismatch".into());
        }
        let doc: Value = serde_json::from_slice(&bytes)?;
        let joints: Vec<String> = serde_json::from_value(doc["joints"].clone())?;
        let sensors: Vec<Sensor> = serde_json::from_value(doc["sensors"].clone())?;
        let dt = doc["dt"].as_f64().ok_or("missing timestep")?;
        let stride: usize = serde_json::from_value(doc["stride"].clone())?;
        if doc["schema"] != "emb.imitation.v1" || dt <= 0. || !(1..=100000).contains(&stride) {
            return Err("invalid imitation contract".into());
        }
        let mut phases = vec![];
        for p in doc["phases"].as_array().ok_or("missing phases")? {
            phases.push(Phase::decode(
                3 * (joints.len() + sensors.len()),
                joints.len(),
                serde_json::from_value(p.clone())?,
            )?);
        }
        if phases.is_empty() {
            return Err("empty policy".into());
        }
        Ok(Self {
            axes: doc["axes"].clone(),
            joints,
            sensors,
            dt,
            stride,
            phases,
            digest,
        })
    }
    pub fn bind(&self, t: &emb_world::scene::Scene, doc: &Value) -> R<Vec<usize>> {
        if t.joints != self.joints || self.dt != t.dt || self.axes != layout(doc, &t.joints)? {
            return Err("imitation joint layout or timestep mismatch".into());
        }
        indices(&t.labels, &self.sensors)
    }
    pub fn act(&self, index: usize, row: &Value, ids: &[usize]) -> R<Vec<f64>> {
        let x = features(row, self.joints.len(), ids, self.dt * self.stride as f64)?;
        Ok(self.phases.get(index).ok_or("phase missing")?.predict(&x)?)
    }
}
fn verified(path: &Path, expected: &Value) -> R<Vec<u8>> {
    let bytes = fs::read(path)?;
    if *expected != hash(&bytes) {
        return Err("damaged demonstration".into());
    }
    Ok(bytes)
}
pub fn train(mut args: impl Iterator<Item = OsString>) -> R<()> {
    let root = PathBuf::from(args.next().ok_or(USAGE)?);
    let output = PathBuf::from(args.next().ok_or(USAGE)?);
    let mut sensors: Vec<Sensor> = vec![];
    let mut roots = vec![root];
    let mut lambda = 0.02;
    while let Some(arg) = args.next() {
        let mut next = || args.next().and_then(|s| s.into_string().ok()).ok_or(USAGE);
        match arg.to_str().ok_or(USAGE)? {
            "--sensor" => {
                let pair = (next()?, next()?);
                if sensors.contains(&pair) {
                    return Err("duplicate sensor".into());
                }
                sensors.push(pair);
            }
            "--add" => roots.push(PathBuf::from(next()?)),
            "--ridge" => lambda = next()?.parse()?,
            _ => return Err(USAGE.into()),
        }
    }
    let mut phases: Vec<Vec<Sample>> = vec![];
    let mut contract = Value::Null;
    let mut sources = vec![];
    let mut demos = 0;
    for root in roots {
        let complete: Value = serde_json::from_slice(&fs::read(root.join("complete.json"))?)?;
        let run: Value =
            serde_json::from_slice(&verified(&root.join("run.json"), &complete["run_sha256"])?)?;
        let hashes = complete["episode_sha256"]
            .as_array()
            .ok_or("missing episode hashes")?;
        if run["key"] != complete["key"]
            || run["config"]["schema"] != "emb.generate.v1"
            || hashes.len() < 2
            || run["config"]["episodes"] != hashes.len()
        {
            return Err("expected at least two completed demonstrations".into());
        }

        let key = run["key"].as_str().ok_or("missing key")?.to_owned();
        if sources.contains(&key) {
            return Err("duplicate demonstration run".into());
        }
        sources.push(key);
        demos += hashes.len();
        for (idx, expected) in hashes.iter().enumerate() {
            let dir = root.join(format!("episode-{idx:06}"));
            let entry: Value =
                serde_json::from_slice(&verified(&dir.join("episode.json"), expected)?)?;
            if entry["index"] != idx || entry["run"] != run["key"] {
                return Err("episode identity mismatch".into());
            }
            let raw = verified(&dir.join("states.jsonl"), &entry["files"]["states.jsonl"])?;
            let mut rows = std::str::from_utf8(&raw)?.lines();
            let mut prev: Value = serde_json::from_str(rows.next().ok_or("empty trajectory")?)?;
            let dt = prev["dt"].as_f64().ok_or("timestep")?;
            let stride: usize = serde_json::from_value(prev["stride"].clone())?;
            let steps: usize = serde_json::from_value(entry["steps"].clone())?;
            let joints: Vec<String> = serde_json::from_value(prev["joints"].clone())?;
            let labels: Vec<Sensor> = serde_json::from_value(prev["parts"].clone())?;
            if prev["tick"] != 0
                || prev["schema"] != "emb.trajectory.v1"
                || dt <= 0.
                || !(1..=100000).contains(&stride)
                || !(1..=1000000).contains(&steps)
                || !(1..=64).contains(&joints.len())
                || 3 * (joints.len() + sensors.len()) > 256
            {
                return Err("invalid demonstration header".into());
            }
            let ids = indices(&labels, &sensors)?;
            let scene: Value = serde_json::from_slice(&verified(
                &dir.join("scene.json"),
                &entry["files"]["scene.json"],
            )?)?;
            let axes = layout(&scene, &joints)?;
            let current = json!({"schema":"emb.imitation.v1","axes":axes,"dt":dt,"joints":joints,"stride":stride,"sensors":sensors});
            if phases.is_empty() {
                contract = current.clone();
                phases.resize_with(steps, Vec::new);
            }
            if current != contract || steps != phases.len() {
                return Err("need phase-aligned demonstrations".into());
            }
            for (i, phase) in phases.iter_mut().enumerate() {
                let x = features(&prev, joints.len(), &ids, dt * stride as f64)?;
                let next: Value = serde_json::from_str(rows.next().ok_or("short trajectory")?)?;
                let u: Vec<f64> = serde_json::from_value(next["action"].clone())?;
                if u.len() != joints.len() || next["tick"] != (i + 1) * stride {
                    return Err("misaligned trajectory".into());
                }
                phase.push((x, u));
                prev = next;
            }
            if rows.next().is_some() {
                return Err("trailing trajectory".into());
            }
        }
    }
    let mut weights = Vec::new();
    let mut means = Vec::new();
    for rows in &phases {
        let p = Phase::fit(rows, lambda)?;
        let n = rows[0].0.len();
        means.push(
            p.parameters()[2 * n..]
                .chunks_exact(n + 3)
                .map(|x| x[1])
                .collect::<Vec<_>>(),
        );
        weights.push(p.parameters().to_vec());
    }
    contract["phases"] = json!(weights);
    let data = serde_json::to_vec(&contract)?;
    let report = json!({"sources":sources,"demos":demos,"steps":phases.len(),"ridge":lambda,"policy_sha256":hash(&data)});
    fs::create_dir(&output)?;
    save(&output.join("policy.json"), &data)?;
    save(&output.join("mean.json"), &serde_json::to_vec(&means)?)?;
    save(
        &output.join("report.json"),
        &serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn causal_features() {
        let row = json!({"tick":2,"qpos":[1,999],"qvel":[2,888],"action":[3],"part_impulse":[[100,100,100],[1,2,3]],"feedback":[999]});
        assert_eq!(
            features(&row, 1, &[1], 0.5).unwrap(),
            [1., 2., 3., 2., 4., 6.]
        );
    }
}
