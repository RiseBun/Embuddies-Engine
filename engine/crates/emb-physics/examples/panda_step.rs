use emb_physics::MujocoRuntime;
use std::time::Instant;

fn main() {
    let lib_path = std::env::var("MUJOCO_LIB").expect("set MUJOCO_LIB");
    let panda_path = std::env::var("PANDA_XML").expect("set PANDA_XML");
    let panda_xml = std::path::Path::new(&panda_path);

    let rt = MujocoRuntime::load(lib_path).expect("load libmujoco.so.3.3.1");
    println!("MuJoCo C runtime version: {}", rt.version());

    let mut sim = rt.load_xml(panda_xml).expect("load Panda robot.xml");
    println!(
        "Loaded Panda MJCF: nq={} nv={} nu={}",
        sim.nq, sim.nv, sim.nu
    );

    let q0 = sim.qpos();
    let snap = sim.snapshot();
    println!("Initial qpos[0..7]: {:?}", &q0[..q0.len().min(7)]);

    let t0 = Instant::now();
    let mut ctrl = vec![0.0f64; sim.nu];
    for step in 0..200 {
        if !ctrl.is_empty() {
            ctrl[0] = 0.8 * ((step as f64) * 0.05).sin();
            if ctrl.len() > 1 {
                ctrl[1] = -0.5;
            }
            if ctrl.len() > 3 {
                ctrl[3] = -1.2;
            }
            sim.set_ctrl(&ctrl).expect("invalid state");
        }
        sim.step();
    }
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let q1 = sim.qpos();
    let l2_delta: f64 = q0
        .iter()
        .zip(q1.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    println!(
        "After 200 steps ({:.2}ms, sim_t={:.3}s): qpos[0..7]={:?}",
        dt_ms,
        sim.time(),
        &q1[..q1.len().min(7)]
    );
    println!("Joint displacement L2={:.4} rad", l2_delta);
    assert!(l2_delta > 0.01, "Panda joints should have moved");

    // Verify deterministic snapshot restore (foundation for P1 multi-world branching)
    sim.restore(&snap).expect("invalid state");
    let q_restored = sim.qpos();
    let err: f64 = q0
        .iter()
        .zip(q_restored.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    println!("Snapshot restore error: {:.2e}", err);
    assert!(err < 1e-12);
    println!("P0_3_MUJOCO_PANDA_RUST_OK");
}
