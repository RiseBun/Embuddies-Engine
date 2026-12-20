use emb_agent::ppo::Policy;
use emb_runtime::training::{self, Layout, Metrics, HORIZON, STRIDE};
use emb_world::scene;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    fs,
    io::Write,
    path::{Path, PathBuf},
};
type R<T> = Result<T, Box<dyn std::error::Error>>;
const HELP:&str="emb ppo TRAIN.json EVAL.json NEW_DIR [--also TRAIN2.json] [--updates 240] [--worlds 32] [--workers 4 | --cuda-physics N] [--seed 7]\nemb rollout SCENE.json RUN_DIR NEW_ACTIONS.json [--steps 32]";
fn digest(raw: &[u8]) -> String {
    format!("{:x}", Sha256::digest(raw))
}
fn input(path: &Path) -> R<(scene::Scene, String)> {
    let raw = fs::read(path)?;
    Ok((scene::compile(&raw)?, digest(&raw)))
}
pub(crate) fn contract(layout: &Layout) -> Value {
    json!({"joints":layout.joints,"limits":layout.limits,"dt":layout.dt,"stride":STRIDE,"schema":"emb.tracking.v1"})
}
fn metric(m: &Metrics) -> Value {
    json!({"held5":m.held,"mae":m.mae,"mean_reward":m.reward})
}
fn publish(path: &Path, raw: &[u8]) -> R<()> {
    let mut f = fs::File::create_new(path)?;
    f.write_all(raw)?;
    f.sync_all()?;
    Ok(())
}
pub fn run(mut args: impl Iterator<Item = OsString>, replay: bool) -> R<()> {
    let first = args.next().ok_or(HELP)?;
    if first == "--help" || first == "-h" {
        println!("{HELP}");
        return Ok(());
    }
    let second = PathBuf::from(args.next().ok_or(HELP)?);
    let out = PathBuf::from(args.next().ok_or(HELP)?);
    if replay {
        let steps = match args.next() {
            None => HORIZON,
            Some(k) if k == "--steps" => args.next().ok_or(HELP)?.to_str().ok_or(HELP)?.parse()?,
            _ => return Err(HELP.into()),
        };
        if args.next().is_some() {
            return Err(HELP.into());
        }
        let raw = fs::read(first)?;
        let mut scene = scene::compile(&raw)?;
        let report: Value = serde_json::from_slice(&fs::read(second.join("report.json"))?)?;
        let checkpoint = fs::read(second.join("policy.emb"))?;
        if report["policy_sha256"] != digest(&checkpoint)
            || report["contract"] != contract(&Layout::read(&scene)?)
        {
            return Err("policy checksum or tracking contract mismatch".into());
        }
        let doc: Value = serde_json::from_slice(&raw)?;
        let goal: Vec<f64> = serde_json::from_value(doc["task"]["goal"].clone())?;
        let actions = training::rollout(&mut scene, &goal, &Policy::decode(&checkpoint)?, steps)?;
        publish(&out, &serde_json::to_vec(&actions)?)?;
        println!(
            "{}",
            json!({"steps":steps,"stride":STRIDE,"joint_positions":scene.world.state.q,"goal":goal})
        );
        return Ok(());
    }
    let mut cuda = None;
    let mut explicit_workers = false;
    let mut paths = vec![PathBuf::from(first)];
    let (mut n, mut workers, mut seed, mut updates) = (32, 4, 7, 240);
    while let Some(opt) = args.next() {
        let val = args.next().ok_or(HELP)?;
        if opt == "--also" {
            paths.push(val.into());
            continue;
        }
        let v = val.to_str().ok_or(HELP)?;
        match opt.to_str().ok_or(HELP)? {
            "--worlds" => n = v.parse()?,
            "--workers" => {
                workers = v.parse()?;
                explicit_workers = true
            }
            "--cuda-physics" if cuda.is_none() => cuda = Some(v.parse::<i32>()?),
            "--seed" => seed = v.parse()?,
            "--updates" => updates = v.parse()?,
            _ => return Err(HELP.into()),
        }
    }
    if explicit_workers && cuda.is_some() {
        return Err("CPU workers and CUDA physics are mutually exclusive".into());
    }
    if paths.len() > n || n > if cuda.is_some() { 4096 } else { 256 } {
        return Err("need one world per scene, at most 256 CPU or 4096 CUDA worlds".into());
    }
    let (scenes, hashes): (Vec<_>, Vec<_>) = paths
        .iter()
        .map(|p| input(p))
        .collect::<R<Vec<_>>>()?
        .into_iter()
        .unzip();
    let (eval, hash) = input(&second)?;
    fs::create_dir(&out)?;
    let mut history = fs::File::create_new(out.join("rounds.jsonl"))?;
    let mut last = Value::Null;
    let result = training::train_with(&scenes, &eval, n, workers, updates, seed, cuda, |row| {
        let [policy_loss, value_loss, approx_kl, clip_fraction] = row.loss;
        last = json!({"done":row.number,"total":updates,"reward":row.reward,"levels":row.levels,"next_levels":row.next,
   "held5":row.wins,"policy_loss":policy_loss,"value_loss":value_loss,"approx_kl":approx_kl,"clip_fraction":clip_fraction});
        writeln!(history, "{last}").map_err(|e| e.to_string())
    })?;
    history.sync_all()?;
    let raw = result.policy;
    publish(&out.join("policy.emb"), &raw)?;
    if fs::read(out.join("policy.emb"))? != raw {
        return Err("checkpoint verification failed".into());
    }
    let mut report = json!({"runner":"emb.ppo.cpu.v1","algorithm":"rust_ppo","optimizer":"rust-adam","rollout":"rust","device":"cpu","physics":"emb-dynamics","contacts":true,
 "worlds":n,"workers":result.workers,"horizon":HORIZON,"updates":updates,"seed":seed,"steps":n*updates*HORIZON,"eval_worlds":n,"dof":result.layout.joints.len(),
 "train_sha256":hashes,"eval_sha256":hash,"policy_sha256":digest(&raw),"contract":contract(&result.layout),
 "before":metric(&result.before[0]),"after":metric(&result.after[0]),
 "stress_before":metric(&result.before[1]),"stress_after":metric(&result.after[1]),
 "curriculum":{"groups":paths.len(),"levels":last["next_levels"],"stress_before":metric(&result.before[1]),"stress_after":metric(&result.after[1])},"last":last});
    let t = result.timing;
    report["timing_s"] = json!({"module":t.module,"baseline":t.baseline,"setup":t.setup,
        "rounds":t.rounds,"checkpoint":t.checkpoint,"evaluation":t.evaluation});
    if let Some(name) = result.gpu {
        report["runner"] = json!("emb.ppo.cuda.v1");
        report["device"] = json!(name);
        report["cuda_ordinal"] = json!(cuda);
        report["physics"] = json!("emb-cuda");
        report["optimizer"] = json!("rust-cuda-adam");
        report["rollout"] = json!("rust-cuda-resident");
        report["training_transfer_bytes"] =
            json!({"upload":result.training_upload,"download":result.training_download});
    }
    publish(
        &out.join("report.tmp"),
        &serde_json::to_vec_pretty(&report)?,
    )?;
    fs::rename(out.join("report.tmp"), out.join("report.json"))?;
    println!("{report}");
    Ok(())
}
