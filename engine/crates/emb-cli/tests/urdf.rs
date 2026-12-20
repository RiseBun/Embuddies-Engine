#[test]
fn urdf_native_tree() {
    use std::{fs, process::Command};
    let dir = std::env::temp_dir().join(format!(
        "emb-urdf-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let xml = include_str!("../../../../examples/inspection.urdf");
    let src = dir.join("input.urdf");
    let dest = dir.join("new.json");
    let run = |text: &str| {
        fs::write(&src, text).unwrap();
        Command::new(env!("CARGO_BIN_EXE_emb"))
            .env("EMB_PYTHON", dir.join("absent"))
            .arg("urdf")
            .arg(&src)
            .arg(&dest)
            .output()
            .unwrap()
    };
    for bad in [
        xml.replace("revolute", "continuous"),
        xml.replace("name=\"slider\"", "name=\"base\""),
        xml.replace("<axis xyz=\"1 0 0\"/>", "<mimic joint=\"yaw\"/>"),
        xml.replace("parent link=\"payload\"", "parent link=\"slider\""),
        xml.replace("upper=\"1\"", "upper=\"NaN\""),
        xml.replace(
            "<sphere radius=\"0.018\"/>",
            "<mesh filename=\"../outside.obj\"/>",
        ),
        xml.replace("<robot", "<!DOCTYPE robot [<!ENTITY bad 'bad'>]><robot"),
    ] {
        assert!(!run(&bad).status.success());
        assert!(!dest.exists());
    }
    let branch=xml.replace("</robot>",r#"<link name="second"><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>
    <joint name="other" type="prismatic"><parent link="beam"/><child link="second"/>
    <origin xyz="0 0 0.2"/><limit lower="0" upper="0.3" effort="10"/></joint></robot>"#);
    let result = run(&branch);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let raw = fs::read(&dest).unwrap();
    assert!(!run(xml).status.success());
    assert_eq!(fs::read(&dest).unwrap(), raw);
    let doc: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(doc["urdf"]["owners"]["payload"], "beam");
    let b = &doc["bodies"];
    assert_eq!(b[1]["inertial"]["mass"], 1.25);
    assert!((b[1]["inertial"]["com"][1].as_f64().unwrap() - 0.008).abs() < 1e-12);
    assert!(b
        .as_array()
        .unwrap()
        .iter()
        .any(|x| x["id"] == "second"
            && (x["inertial"]["mass"].as_f64().unwrap() - 0.6).abs() < 1e-12));
    let mut scene = emb_world::scene::compile(&raw).unwrap();
    assert_eq!(scene.joints.len(), 3);
    scene.world.advance(&[0.1, 0.01, 0.01], 10).unwrap();
    assert!(scene.world.state.q[0] > 0.);
    fs::remove_file(&dest).unwrap();
    fs::write(
        dir.join("tip.obj"),
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n",
    )
    .unwrap();
    let mesh = run(&xml.replace(
        "<sphere radius=\"0.018\"/>",
        "<mesh filename=\"tip.obj\" scale=\"0.01 0.01 0.01\"/>",
    ));
    assert!(
        mesh.status.success(),
        "{}",
        String::from_utf8_lossy(&mesh.stderr)
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn authored_visuals_keep_contacts_and_labels_separate() {
    use std::{fs, path::Path, process::Command};
    let dir = std::env::temp_dir().join(format!(
        "emb-visual-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    fs::copy(
        examples.join("inspection-visual.urdf"),
        dir.join("arm.urdf"),
    )
    .unwrap();
    fs::write(dir.join("moves.json"), "[[0.2,0.02],[0.25,0.04]]").unwrap();
    let run = |args: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_emb"))
            .env("EMB_PYTHON", dir.join("absent"))
            .current_dir(&dir)
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        result.stdout
    };
    run(&["urdf", "arm.urdf", "full.json"]);
    run(&["urdf", "arm.urdf", "proxy.json", "--collision-only"]);
    let a = run(&["simulate", "proxy.json", "moves.json", "--frames", "proxy"]);
    let b = run(&[
        "simulate",
        "full.json",
        "moves.json",
        "--frames",
        "full",
        "--visual",
        "--studio",
    ]);
    assert_eq!(a, b);
    assert_ne!(
        fs::read(dir.join("full/depth.f32")).unwrap(),
        fs::read(dir.join("proxy/depth.f32")).unwrap()
    );
    let meta: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("full/camera.json")).unwrap()).unwrap();
    assert_eq!(meta["camera_labels"].as_array().unwrap().len(), 17);
    assert_eq!(meta["frames"], 3);
    fs::remove_dir_all(dir).unwrap();
}
