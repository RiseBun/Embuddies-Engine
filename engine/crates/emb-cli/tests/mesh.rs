use std::{fs, process::Command};
fn case(name: &str, src: &str, run: impl Fn(&dyn Fn(&[&str]) -> std::process::Output)) {
    let dir = std::env::temp_dir().join(format!("emb-{name}-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("recipe.json"), src).unwrap();
    run(&|args| {
        Command::new(env!("CARGO_BIN_EXE_emb"))
            .current_dir(&dir)
            .env("EMB_PYTHON", dir.join("missing"))
            .arg("mesh")
            .args(args)
            .output()
            .unwrap()
    });
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn independent_conversion() {
    case("box", r#"{"kind":"box","size":[40,60,80]}"#, |cmd| {
        for args in [
            &["recipe.json", "a.obj", "--scale", "0.001"][..],
            &["a.obj", "b.stl"],
            &["b.stl", "c.json", "--convex"],
        ] {
            let r = cmd(args);
            assert!(r.status.success(), "{:?}", r);
            let v: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
            assert!((v["volume_m3"].as_f64().unwrap() - 0.000192).abs() < 1e-10);
        }
        assert!(!cmd(&["a.obj", "c.json"]).status.success());
        assert!(!cmd(&["a.obj", "--scale", "NaN"]).status.success());
    });
}
#[test]
fn sphere_fits_a_single_cell() {
    case("round", r#"{"kind":"sphere","radius":0.1}"#, |cmd| {
        let r = cmd(&["recipe.json", "a.json"]);
        assert!(r.status.success(), "{:?}", r);
        let v: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        assert_eq!(v["collision_cells"], 1);
    });
}
