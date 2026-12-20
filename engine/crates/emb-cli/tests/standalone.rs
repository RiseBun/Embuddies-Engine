use std::{fs, path::Path, process::Command};
#[test]
fn simulate_without_interpreter() {
    let dir = std::env::temp_dir().join(format!(
        "emb-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/linear.json");
    let frames = dir.join("frames");
    let actions = dir.join("actions.json");
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_emb"))
            .env("EMB_PYTHON", dir.join("missing"))
            .arg("simulate")
            .arg(&input)
            .arg(&actions)
            .args(["--stride", "10", "--frames"])
            .arg(&frames)
            .output()
            .unwrap()
    };
    fs::write(&actions, "[[0,1]]").unwrap();
    assert!(!run().status.success());
    assert!(!frames.exists());
    fs::write(&actions, "[[0.25],[0.2]]").unwrap();
    let out = run();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!run().status.success());
    assert_eq!(out.stdout, fs::read(frames.join("states.jsonl")).unwrap());
    let rows: Vec<serde_json::Value> = std::str::from_utf8(&out.stdout)
        .unwrap()
        .lines()
        .map(|x| serde_json::from_str(x).unwrap())
        .collect();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[2]["tick"], 20);
    assert_eq!(rows[1]["action"][0], 0.25);
    assert_eq!(rows[0]["joints"][0], "linear");
    assert_eq!(rows[0]["free_bodies"][0], "payload");
    for (name, n) in [
        ("rgb.u8", 3),
        ("part.u16", 2),
        ("depth.f32", 4),
        ("normal.f32", 12),
    ] {
        assert_eq!(
            fs::metadata(frames.join(name)).unwrap().len(),
            n * 160 * 120 * 3
        );
        fs::remove_file(frames.join(name)).unwrap();
    }
    for name in ["states.jsonl", "camera.json"] {
        fs::remove_file(frames.join(name)).unwrap();
    }
    fs::remove_file(actions).unwrap();
    fs::remove_dir(frames).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[test]
fn edit_is_atomic_and_standalone() {
    let dir = std::env::temp_dir().join(format!(
        "emb-edits-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    let input = root.join("linear.json");
    let patch = root.join("workcell-edit.json");
    let output = dir.join("edited.json");
    let invalid = dir.join("invalid.json");
    fs::write(
        &invalid,
        r#"{"ops":[{"op":"goal","value":[0.15]},{"op":"remove_body","body":"missing"}]}"#,
    )
    .unwrap();
    let run = |p: &Path, commit: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_emb"));
        cmd.env("EMB_PYTHON", dir.join("missing"))
            .arg("edit")
            .arg(&input)
            .arg(p);
        if commit {
            cmd.arg(&output);
        }
        cmd.output().unwrap()
    };
    assert!(!run(&invalid, true).status.success());
    assert!(!output.exists());
    let dry = run(&patch, false);
    assert!(dry.status.success());
    assert!(!output.exists());
    let done = run(&patch, true);
    assert!(done.status.success());
    assert_eq!(dry.stdout, done.stdout);
    let bytes = fs::read(&output).unwrap();
    assert!(!run(&patch, true).status.success());
    assert_eq!(bytes, fs::read(&output).unwrap());
    let doc: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(doc["bodies"][3]["id"], "carrier");
    fs::remove_file(output).unwrap();
    fs::remove_file(invalid).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[cfg(feature = "research")]
#[test]
fn ppo_training_and_policy_are_standalone_and_reproducible() {
    let dir = std::env::temp_dir().join(format!(
        "emb-ppo-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let scene = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/linear.json");
    let cmd = || {
        let mut c = Command::new(env!("CARGO_BIN_EXE_emb"));
        c.env("EMB_PYTHON", dir.join("missing"));
        c
    };
    let train = |workers: &str| {
        cmd()
            .arg("ppo")
            .arg(&scene)
            .arg(&scene)
            .arg(dir.join(workers))
            .args(["--worlds", "5", "--workers", workers, "--updates", "2"])
            .output()
            .unwrap()
    };
    for workers in ["1", "3"] {
        let result = train(workers);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(report["steps"], 320);
    }
    for item in ["rounds.jsonl", "policy.emb"] {
        assert_eq!(
            fs::read(dir.join("1").join(item)).unwrap(),
            fs::read(dir.join("3").join(item)).unwrap()
        );
    }
    assert!(!train("1").status.success());
    let actions = dir.join("commands.json");
    let replay = |s: &Path| {
        cmd()
            .arg("rollout")
            .arg(s)
            .arg(dir.join("1"))
            .arg(&actions)
            .output()
            .unwrap()
    };
    assert!(replay(&scene).status.success());
    let commands: Vec<Vec<f64>> = serde_json::from_slice(&fs::read(&actions).unwrap()).unwrap();
    assert_eq!(commands.len(), 32);
    assert!(!replay(&scene).status.success());
    fs::remove_file(&actions).unwrap();
    let other = dir.join("other.json");
    let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&scene).unwrap()).unwrap();
    doc["dt"] = serde_json::json!(0.004);
    fs::write(&other, doc.to_string()).unwrap();
    assert!(!replay(&other).status.success());
    fs::write(dir.join("1/policy.emb"), "broken").unwrap();
    assert!(!replay(&scene).status.success());
    assert!(!actions.exists());
    for run in ["1", "3"] {
        for f in ["rounds.jsonl", "report.json", "policy.emb"] {
            fs::remove_file(dir.join(run).join(f)).unwrap();
        }
        fs::remove_dir(dir.join(run)).unwrap();
    }
    fs::remove_file(other).unwrap();
    fs::remove_dir(dir).unwrap();
}
