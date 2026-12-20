use std::{fs, path::Path, process::Command};
#[test]
fn independent_episodes_and_resume() {
    let dir = std::env::temp_dir().join(format!(
        "emb-episodes-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let family = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/linear.json");
    let run = |output: &str, count: &str, flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_emb"))
            .env("EMB_PYTHON", dir.join("absent"))
            .current_dir(&dir)
            .arg("episodes")
            .arg(&family)
            .arg(output)
            .args(["--episodes", "4", "--workers", count, "--shooting"])
            .args(flags)
            .output()
            .unwrap()
    };
    let one = run("serial", "1", &[]);
    assert!(
        one.status.success(),
        "{}",
        String::from_utf8_lossy(&one.stderr)
    );
    assert!(run("parallel", "3", &[]).status.success());
    let data = dir.join("parallel");
    let manifest = fs::read(data.join("complete.json")).unwrap();
    assert_eq!(
        manifest,
        fs::read(dir.join("serial/complete.json")).unwrap()
    );
    assert_ne!(
        fs::read(data.join("episode-000000/scene.json")).unwrap(),
        fs::read(data.join("episode-000001/scene.json")).unwrap()
    );
    assert!(!run("parallel", "3", &[]).status.success());
    assert!(!run("parallel", "3", &["--resume", "--seed", "1"])
        .status
        .success());
    fs::remove_file(data.join("complete.json")).unwrap();
    fs::rename(data.join("episode-000002"), data.join(".interrupted")).unwrap();
    let resumed = run("parallel", "2", &["--resume"]);
    assert!(resumed.status.success());
    let report: serde_json::Value = serde_json::from_slice(&resumed.stdout).unwrap();
    assert_eq!(report["reused"], 3);
    assert_eq!(report["written"], 1);
    assert_eq!(manifest, fs::read(data.join("complete.json")).unwrap());
    let bad = data.join("episode-000001/states.jsonl");
    fs::write(&bad, "bad data").unwrap();
    assert!(!run("parallel", "1", &["--resume"]).status.success());
    assert_eq!(fs::read_to_string(bad).unwrap(), "bad data");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn servo_preserves_release_and_rejects_mismatched_resume() {
    let dir = std::env::temp_dir().join(format!(
        "emb-force-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let ex = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    let settings = dir.join("settings.json");
    fs::copy(ex.join("transfer-servo.json"), &settings).unwrap();
    let run = |out: &str, flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_emb"))
            .current_dir(&dir)
            .arg("episodes")
            .arg(ex.join("transfer.json"))
            .arg(out)
            .args(["--episodes", "1", "--actions"])
            .arg(ex.join("transfer-actions.json"))
            .args(["--stride", "20", "--servo"])
            .arg(&settings)
            .args(flags)
            .output()
            .unwrap()
    };
    assert!(run("capture", &[]).status.success());
    let text = fs::read_to_string(dir.join("capture/episode-000000/states.jsonl")).unwrap();
    let rows: Vec<serde_json::Value> = text
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(rows.len(), 61);
    assert_eq!(rows[1]["action"], rows[1]["nominal_action"]);
    assert!(rows[11..40]
        .iter()
        .any(|r| r["action"] != r["nominal_action"]));
    assert!(rows[41..]
        .iter()
        .all(|r| r["action"] == r["nominal_action"]));
    assert!(run("capture", &["--resume"]).status.success());
    let mut spec: serde_json::Value =
        serde_json::from_slice(&fs::read(&settings).unwrap()).unwrap();
    spec[0]["ratio"] = 1.into();
    fs::write(&settings, spec.to_string()).unwrap();
    assert!(!run("capture", &["--resume"]).status.success());
    spec[1]["joint"] = "left".into();
    fs::write(&settings, spec.to_string()).unwrap();
    assert!(!run("invalid", &[]).status.success());
    fs::remove_dir_all(dir).unwrap();
}
