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
