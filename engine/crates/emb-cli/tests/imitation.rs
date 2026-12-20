use std::{fs, path::Path, process::Command};
#[test]
fn native_imitation_contract() {
    let dir = std::env::temp_dir().join(format!(
        "emb-imitation-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let ex = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    for name in ["linear.json", "linear-actions.json"] {
        fs::copy(ex.join(name), dir.join(name)).unwrap();
    }
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_emb"))
            .current_dir(&dir)
            .env("EMB_PYTHON", dir.join("absent"))
            .args(args)
            .output()
            .unwrap()
    };
    for (name, seed) in [("a", "1"), ("b", "2")] {
        let out = run(&[
            "episodes",
            "linear.json",
            name,
            "--actions",
            "linear-actions.json",
            "--stride",
            "10",
            "--episodes",
            "3",
            "--seed",
            seed,
        ]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert!(!run(&["imitate", "a", "bad", "--add", "a"]).status.success());
    assert!(!run(&["imitate", "a", "bad", "--sensor", "unknown", "pad"])
        .status
        .success());
    let out = run(&["imitate", "a", "policy", "--add", "b"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["demos"], 6);
    let flags = [
        "episodes",
        "linear.json",
        "test",
        "--imitation",
        "policy",
        "--episodes",
        "1",
    ];
    let result = run(&flags);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let expected: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("linear-actions.json")).unwrap()).unwrap();
    let data = fs::read_to_string(dir.join("test/episode-000000/states.jsonl")).unwrap();
    assert_eq!(data.lines().count(), expected.as_array().unwrap().len() + 1);
    for (k, line) in data.lines().skip(1).enumerate() {
        let r: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(r["action"][0].as_f64(), expected[k][0].as_f64());
    }
    let mut doc: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("linear.json")).unwrap()).unwrap();
    doc["dt"] = 0.001.into();
    fs::write(dir.join("linear.json"), doc.to_string()).unwrap();
    assert!(!run(&[
        "episodes",
        "linear.json",
        "wrong",
        "--imitation",
        "policy",
        "--episodes",
        "1"
    ])
    .status
    .success());
    fs::write(dir.join("policy/policy.json"), "{}").unwrap();
    assert!(!run(&[
        "episodes",
        "linear.json",
        "wrong2",
        "--imitation",
        "policy",
        "--episodes",
        "1"
    ])
    .status
    .success());
    fs::write(dir.join("a/episode-000000/states.jsonl"), "{}").unwrap();
    assert!(!run(&["imitate", "a", "bad"]).status.success());
    fs::remove_dir_all(dir).unwrap();
}
