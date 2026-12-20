use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=EMB_CUDA_BUILD");
    let dir = PathBuf::from("../emb-dynamics/src");
    for file in [
        "device.rs",
        "camera",
        "reach_device.rs",
        "actor_device.rs",
        "learn_device.rs",
        "bridge_device.rs",
        "tracking.rs",
        "equations.rs",
        "tendon.rs",
        "wrap.rs",
        "fluid.rs",
        "integration.rs",
        "contact/rk.rs",
        "smooth.rs",
        "sparse.rs",
        "device_link.rs",
        "contact.rs",
        "pins.rs",
        "compliance.rs",
        "mj_port.rs",
        "pyramid.rs",
        "elliptic.rs",
        "local_contact.rs",
        "broadphase.rs",
        "fixed.rs",
        "collision.rs",
        "convex.rs",
        "convex_device.rs",
        "contact_device.rs",
        "tactile_device.rs",
        "contact/policy.rs",
    ] {
        println!("cargo:rerun-if-changed={}", dir.join(file).display());
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("device.ptx");
    if env::var("EMB_CUDA_BUILD").as_deref() != Ok("1") {
        fs::write(out, "").unwrap();
        return;
    }
    // Only the standalone no_std device crate uses the experimental PTX ABI.
    let training = env::var_os("CARGO_FEATURE_RESEARCH").is_some();
    let status = Command::new(env::var_os("RUSTC").unwrap())
        .env("RUSTC_BOOTSTRAP", "emb_device")
        .args([
            "--edition=2021",
            "--crate-name",
            "emb_device",
            "--crate-type=cdylib",
            "--target=nvptx64-nvidia-cuda",
            "-Ctarget-cpu=sm_75",
            "-Cpanic=abort",
            "-Copt-level=3",
            "-Clto=fat",
            "--emit=asm",
            "-o",
        ])
        .arg(&out)
        .args(if training {
            &["--cfg", "research"][..]
        } else {
            &[]
        })
        .arg(dir.join("device.rs"))
        .status()
        .expect("compile Rust CUDA kernel");
    assert!(
        status.success(),
        "install target via rustup target add nvptx64-nvidia-cuda"
    );
    // rustc's prebuilt core can leave an external bounds panic symbol after
    // LTO. A trapped kernel must fail, never proceed with an invalid index.
    let mut ptx = fs::read_to_string(&out).unwrap();
    while let Some(start) = ptx.find(".extern .func") {
        let end = start + ptx[start..].find(';').expect("invalid PTX declaration");
        let decl = &ptx[start + 8..end];
        assert!(
            decl.contains("panic_bounds_check")
                || decl.contains("slice_end_index_len_fail")
                || decl.contains("slice_index_order_fail")
                || decl.contains("slice_start_index_len_fail")
                || decl.contains("slice_index_fail"),
            "unhandled PTX dependency: {decl}"
        );
        ptx.replace_range(start..=end, &format!("{decl} {{ trap; ret; }}"));
    }
    assert!(ptx.contains(".entry gather_joints("));
    assert!(ptx.contains(".entry gather_tactile("));
    assert!(ptx.contains(".entry tactile_reflex("));
    assert_eq!(ptx.contains(".entry actor_step("), training);
    assert_eq!(ptx.contains(".entry ppo_step("), training);
    assert_eq!(ptx.contains(".entry ppo_bridge("), training);
    assert!(ptx.contains(".entry camera_pixel("));
    assert!(ptx.contains(".entry prepare_reach(") && ptx.contains(".entry score_reach("));
    assert!(ptx.contains(".entry advance(") && ptx.contains(".entry advance_contact("));
    fs::write(out, ptx).unwrap();
}
