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
const HELP:&str="emb ppo TRAIN.json EVAL.json NEW_DIR [--also TRAIN2.json] [--updates 240] [--worlds 32] [--workers 4 | --cuda-physics N] [--seed 7] [--goals raw|screened] [--controller absolute|residual]\nemb assess SCENE.json [--policy DIR]... [--worlds N] [--workers N] [--seed N]\nemb rollout SCENE.json RUN_DIR NEW_ACTIONS.json [--steps 32]";
pub(crate) fn digest(raw: &[u8]) -> String {
    format!("{:x}", Sha256::digest(raw))
}
fn input(path: &Path) -> R<(scene::Scene, String)> {
    let raw = fs::read(path)?;
    Ok((scene::compile(&raw)?, digest(&raw)))
}
pub(crate) fn contract(layout: &Layout) -> Value {
    json!({"joints":layout.joints,"limits":layout.limits,"dt":layout.dt,"stride":STRIDE,"schema":"emb.tracking.v1"})
}
pub(crate) fn metric(m: &Metrics) -> Value {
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
        let (policy, _, _) = checkpoint(&second, &Layout::read(&scene)?)?;
        let doc: Value = serde_json::from_slice(&raw)?;
        let goal: Vec<f64> = serde_json::from_value(doc["task"]["goal"].clone())?;
        let actions = training::rollout(&mut scene, &goal, &policy, steps)?;
        publish(&out, &serde_json::to_vec(&actions)?)?;
        println!(
            "{}",
            json!({"steps":steps,"stride":STRIDE,"joint_positions":scene.world.state.q,"goal":goal})
        );
        return Ok(());
    }
    let mut cuda = None;
    let mut screened = false;
    let mut residual = false;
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
            "--controller" => {
                residual = match v {
                    "absolute" => false,
                    "residual" => true,
                    _ => return Err(HELP.into()),
                }
            }
            "--goals" => {
                screened = match v {
                    "raw" => false,
                    "screened" => true,
                    _ => return Err(HELP.into()),
                }
            }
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
    let result = training::train_configured(
        &scenes,
        &eval,
        n,
        workers,
        updates,
        seed,
        cuda,
        screened,
        residual,
        |row| {
            let [policy_loss, value_loss, approx_kl, clip_fraction] = row.loss;
            last = json!({"done":row.number,"total":updates,"reward":row.reward,"levels":row.levels,"next_levels":row.next,
   "held5":row.wins,"policy_loss":policy_loss,"value_loss":value_loss,"approx_kl":approx_kl,"clip_fraction":clip_fraction});
            writeln!(history, "{last}").map_err(|e| e.to_string())
        },
    )?;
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
    report["controller"] = json!(if residual { "residual" } else { "absolute" });
    report["training_goals"] = json!(if screened { "screened" } else { "raw" });
    report["evaluation_goals"] = report["training_goals"].clone();
    report["screen"] = stats(&result.screened);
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
fn stats(s: &training::goals::Screen) -> Value {
    json!({"tested":s.tested,"blocked":s.blocked,"endpoint_overlap":s.endpoint_overlap,"path_only":s.blocked-s.endpoint_overlap,"replacements":s.replacements,"attempts":s.attempts})
}
fn audited(a: &training::AuditScore) -> Value {
    let mut row = a
        .metrics
        .as_ref()
        .map(metric)
        .unwrap_or_else(|| json!({"held5":0,"mae":null,"mean_reward":null}));
    row["completed"] = json!(a.completed);
    row["failures"] = json!(a.failures);
    row
}
pub fn assess(mut args: impl Iterator<Item = OsString>) -> R<()> {
    let (scene, hash) = input(&PathBuf::from(args.next().ok_or(HELP)?))?;
    let layout = Layout::read(&scene)?;
    let (mut n, mut workers, mut seed) = (32, 4, 7);
    let mut policies = vec![];
    let mut ids = vec![];
    while let Some(k) = args.next() {
        let value = args.next().ok_or(HELP)?;
        if k == "--policy" {
            let dir = PathBuf::from(value);
            let (policy, _, id) = checkpoint(&dir, &layout)?;
            policies.push(policy);
            ids.push(id);
            continue;
        }
        let v = value.to_str().ok_or(HELP)?;
        match k.to_str().ok_or(HELP)? {
            "--worlds" => n = v.parse()?,
            "--workers" => workers = v.parse()?,
            "--seed" => seed = v.parse()?,
            _ => return Err(HELP.into()),
        }
    }
    let mut report = json!({"schema":"emb.tracking.audit.v1","scene_sha256":hash,"seed":seed,"worlds":n,"contract":contract(&layout),"horizon":HORIZON});
    for (key, replace) in [("raw", false), ("screened", true)] {
        let a = training::audit(&scene, &policies, n, workers, seed, replace)?;
        let rows: Vec<_> = a
            .policies
            .iter()
            .zip(&ids)
            .map(|(m, id)| json!({"sha256":id,"normal":audited(&m[0]),"stress":audited(&m[1])}))
            .collect();
        report[key] = json!({"screen":stats(&a.screen),"normalized_goals":a.goals.chunks_exact(layout.joints.len()).collect::<Vec<_>>(),"servo":{"normal":audited(&a.servo[0]),"stress":audited(&a.servo[1])},"policies":rows});
    }
    println!("{report}");
    Ok(())
}

pub(crate) fn checkpoint(dir: &Path, layout: &Layout) -> R<(Policy, Value, String)> {
    let report: Value = serde_json::from_slice(&fs::read(dir.join("report.json"))?)?;
    let data = fs::read(dir.join("policy.emb"))?;
    let id = digest(&data);
    if report["policy_sha256"] != id || report["contract"] != contract(layout) {
        return Err("policy checksum or tracking contract mismatch".into());
    }
    let policy = Policy::decode(&data)?;
    if policy.dof() != layout.joints.len() {
        return Err("policy dimension mismatch".into());
    }
    Ok((policy, report["contract"].clone(), id))
}
