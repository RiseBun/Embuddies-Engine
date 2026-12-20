use emb_world::{mjcf::from_upload, scene};
use serde_json::Value;
use std::collections::HashMap;

#[test]
fn pivot_frames_defaults_and_one_pass_welding() {
    let text = from_upload(
        include_str!("../../../../examples/gantry.xml"),
        &HashMap::new(),
    )
    .unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    let bodies = doc["bodies"].as_array().unwrap();
    assert_eq!(bodies.len(), 4);
    assert!(bodies[1].get("inertial").is_none());
    assert_eq!(bodies[2]["parts"].as_array().unwrap().len(), 3);
    assert!((bodies[2]["inertial"]["mass"].as_f64().unwrap() - 0.9613273519984766).abs() < 1e-12);
    assert_eq!(bodies[2]["parts"][0]["rgba"][0], 0.94);
    assert_eq!(bodies[3]["parts"].as_array().unwrap().len(), 2);
    let mut s = scene::compile(text.as_bytes()).unwrap();
    assert_eq!(s.joints, ["rail", "arm", "wrist"]);
    s.world.advance(&[0.1, -0.2, 0.3], 50).unwrap();
    assert!(s
        .world
        .state
        .v
        .iter()
        .all(|x| x.is_finite() && x.abs() > 1e-6));
}
#[test]
fn explicit_attachments_and_name_roundtrip() {
    let root = r#"<mujoco><worldbody><include file="arm.xml"/></worldbody></mujoco>"#;
    let body=br#"<mujocoinclude><body name="arm.L"><joint name="joint.L" type="slide"/><geom name="arm.L" type="sphere" size=".1"/></body></mujocoinclude>"#;
    assert!(from_upload(root, &HashMap::new()).is_err());
    let mut files = HashMap::from([("arm.xml".to_owned(), body.as_slice())]);
    let doc: Value = serde_json::from_str(&from_upload(root, &files).unwrap()).unwrap();
    let name = doc["mjcf"]["joints"]["joint.L"].as_str().unwrap();
    assert_eq!(doc["mjcf"]["original_names"][name], "arm.L");
    assert_ne!(doc["bodies"][0]["parts"][0]["id"], name);
    assert!(from_upload(&root.replace("arm.xml", "../arm.xml"), &files).is_err());
    files.insert("arm.xml".into(), root.as_bytes());
    assert!(from_upload(root, &files).is_err());
}
#[test]
fn reject_unsupported_physics() {
    for xml in [
        r#"<mujoco><option integrator="invalid"/><worldbody><geom size=".1"/></worldbody></mujoco>"#,
        r#"<mujoco><worldbody><body><joint type="hinge" stiffness="-1"/><geom size=".1"/></body></worldbody></mujoco>"#,
        r#"<mujoco><worldbody><body><freejoint/><geom size=".1"/><body><joint/><geom size=".1"/></body></body></worldbody></mujoco>"#,
        r#"<mujoco><worldbody><geom type="sphere" size=".1"/></worldbody><actuator><motor joint="missing"/></actuator></mujoco>"#,
    ] {
        assert!(from_upload(xml, &HashMap::new()).is_err(), "{xml}");
    }
}

#[test]
fn masks_and_exclusions_apply_to_initial_geometry_and_steps() {
    for (opts, floor, load, contacts, active) in [
        ("", "", "", "", true),
        (
            "",
            "contype='4' conaffinity='0'",
            "contype='0' conaffinity='4'",
            "",
            true,
        ),
        (
            "",
            "contype='4' conaffinity='0'",
            "contype='0' conaffinity='2'",
            "",
            false,
        ),
        (
            "",
            "",
            "",
            "<contact><exclude body1='load' body2='world'/></contact>",
            false,
        ),
        ("<flag contact='disable'/>", "", "", "", false),
    ] {
        let xml = format!(
            "<mujoco><option cone='elliptic'>{opts}</option>
          <worldbody><geom type='box' size='.5 .5 .05' {floor}/></worldbody>
          <worldbody><body name='load' pos='0 0 .099'><freejoint/>
          <geom type='sphere' size='.05' {load}/></body></worldbody>{contacts}</mujoco>"
        );
        let data = from_upload(&xml, &HashMap::new()).unwrap();
        let mut s = scene::compile(data.as_bytes()).unwrap();
        assert_eq!(s.world.initial_penetration() > 0., active);
        s.world.advance(&[], 1).unwrap();
        assert_eq!(!s.world.contacts.is_empty(), active);
    }
}
#[test]
fn reject_ambiguous_contact_settings() {
    for extra in [
        "<option cone='unknown'/>",
        "<option><flag gravity='none'/></option>",
        "<contact><exclude body1='world' body2='missing'/></contact>",
    ] {
        let xml = format!("<mujoco>{extra}<worldbody><geom size='.2'/></worldbody></mujoco>");
        assert!(from_upload(&xml, &HashMap::new()).is_err());
    }
}

#[test]
fn tendon_routes_and_rejected_inputs() {
    let xml = include_str!("../../../../examples/tendons.xml");
    let raw = from_upload(xml, &HashMap::new()).unwrap();
    let mut t = scene::compile(raw.as_bytes()).unwrap();
    let initial = t.world.cable_segments();
    assert_eq!(initial.len(), 3);
    assert!((t.world.tendon_state()[1].0 - 0.9085598746146148).abs() < 1e-12);
    t.world.advance(&[0.42, 0.13], 200).unwrap();
    assert_ne!(initial, t.world.cable_segments());
    assert_ne!(t.world.tendon_state()[1].1, 0.);
    for invalid in [
        xml.replace("divisor=\"2\"", "divisor=\"0\""),
        xml.replace("joint=\"pivot\"", "joint=\"missing\""),
        xml.replace("site=\"idler\"", "site=\"bad\""),
        xml.replace("-.008 .01", ".01 -.008"),
        xml.replace("tendon=\"differential\"", "tendon=\"missing\""),
        xml.replace("<site site=\"left\"/>", "<geom geom=\"obstacle\"/>"),
    ] {
        assert!(from_upload(&invalid, &HashMap::new()).is_err());
    }
}

#[test]
fn fixed_guide_applies_force_to_both_ends() {
    let xml = include_str!("../../../../examples/wrap.xml");
    let raw = from_upload(xml, &HashMap::new()).unwrap();
    let mut t = scene::compile(raw.as_bytes()).unwrap();
    let path = t.world.cable_segments();
    assert!(path.len() > 3);
    for pair in path.windows(2) {
        let [x, _, z] = pair[0][1];
        assert_eq!(pair[0][1], pair[1][0]);
        assert!((x.hypot(z - 0.45) - 0.11).abs() < 1e-12);
    }
    assert!((t.world.tendon_state()[0].0 - 0.5765639188486646).abs() < 1e-12);
    t.world.advance(&[0., 0.], 1).unwrap();
    assert!(t.world.state.v[0] > 0.);
    assert!(t.world.state.v[1] < 0.);
    assert!(t.world.tendon_state()[0].1 < 0.);
}

#[test]
fn channel_mass_modes_keep_original_faces() {
    let xml = include_str!("../../../../examples/channel.xml");
    let mut topology = None;
    for (mode, expected) in [
        ("exact", 0.75264),
        ("legacy", 0.9265460596413031),
        ("convex", 0.96768),
        ("shell", 41.472),
    ] {
        let doc = from_upload(&xml.replace("exact", mode), &HashMap::new()).unwrap();
        let s: Value = serde_json::from_str(&doc).unwrap();
        let parts = s["bodies"][0]["parts"].as_array().unwrap();
        let (mass, center, _) = emb_geometry::mass::compound(parts).unwrap();
        assert!((mass - expected).abs() < 1e-11);
        assert!((center[0] - 0.13).abs() < 1e-12);
        let faces = &parts[0]["faces"];
        assert_eq!(faces.as_array().unwrap().len(), 28);
        assert_eq!(topology.get_or_insert_with(|| faces.clone()), faces);
        assert_eq!(s["collision_proxies"]["fork"], "convex_hull");
        let scene = scene::compile(doc.as_bytes()).unwrap();
        let skin = emb_world::visual::compile(&s, &scene.joints, &scene.labels)
            .unwrap()
            .unwrap();
        assert_eq!(skin.labels.len(), scene.labels.len() + 1);
        assert_eq!(skin.source_parts.last(), Some(&Some(0)));
        assert_eq!(skin.labels.last().unwrap().1, "fork@surface");
    }
}

#[test]
fn inline_mesh_cloud_and_invalid_topology() {
    let xml = r#"<mujoco><asset><mesh name="a" vertex="0 0 0 1 0 0 0 1 0 0 0 1 .1 .1 .1"/></asset>
    <worldbody><geom type="mesh" mesh="a"/></worldbody></mujoco>"#;
    let doc = from_upload(xml, &HashMap::new()).unwrap();
    let s: Value = serde_json::from_str(&doc).unwrap();
    assert_eq!(
        s["bodies"][0]["parts"][0]["faces"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    for attr in [
        "scale='0 1 1'",
        "refquat='0 0 0 0'",
        "inertia='other'",
        "face='0 2 5'",
        "face='1 2'",
        "face='0 1 2'",
        "file='absent.obj'",
    ] {
        let bad = xml.replace("vertex=", &format!("{attr} vertex="));
        assert!(from_upload(&bad, &HashMap::new()).is_err(), "{attr}");
    }
    assert!(from_upload(
        &xml.replace("0 0 1 .1 .1 .1", "1 1 0 .1 .1 0"),
        &HashMap::new()
    )
    .is_err());
}

#[test]
fn wind_is_a_world_load_and_invalid_media_are_rejected() {
    let xml = include_str!("../../../../examples/wind.xml");
    let run = |wind: &str, gravity: &str| {
        let raw = from_upload(
            &xml.replace("3 -1 2", wind).replace("0 0 -2", gravity),
            &HashMap::new(),
        )
        .unwrap();
        let mut scene = scene::compile(raw.as_bytes()).unwrap();
        scene.world.advance(&[0., 0.], 1).unwrap();
        scene.world.state.v[0]
    };
    // Gravity couples into yaw through the speed-dependent effective inertia.
    // Check the loaded case against MuJoCo and isolate wind for the symmetry test.
    for (wind, expected) in [
        ("0 3 0", 0.0019473012316388169),
        ("0 -3 0", -0.0019101493387523826),
    ] {
        assert!((run(wind, "0 0 -2") - expected).abs() < 1e-12);
    }
    let right = run("0 3 0", "0 0 0");
    let left = run("0 -3 0", "0 0 0");
    assert!(right > 0. && left < 0.);
    assert!((right + left).abs() < 1e-8);
    for bad in [
        xml.replace("1.225", "-1"),
        xml.replace(".018", "-1"),
        xml.replace("3 -1 2", "0 0"),
    ] {
        assert!(from_upload(&bad, &HashMap::new()).is_err());
    }
}

#[test]
fn passive_joint_spring_respects_angle_units() {
    let xml = r#"<mujoco><worldbody><body><joint type="hinge" stiffness="1" springref="90"/><geom size=".1"/></body></worldbody></mujoco>"#;
    let raw = from_upload(xml, &HashMap::new()).unwrap();
    let mut t = scene::compile(raw.as_bytes()).unwrap();
    let doc: Value = serde_json::from_str(&raw).unwrap();
    assert!(
        (doc["bodies"][0]["joint"]["springref"].as_f64().unwrap() - std::f64::consts::FRAC_PI_2)
            .abs()
            < 1e-12
    );
    t.world.advance(&[0.], 1).unwrap();
    assert!(t.world.state.v[0] > 0.);
}
