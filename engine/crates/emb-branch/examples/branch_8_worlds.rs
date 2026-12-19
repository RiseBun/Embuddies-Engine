use emb_branch::{simulate_branches_parallel, BranchSpec};
use emb_physics::MujocoRuntime;
use std::time::Instant;

fn main() {
    let lib_path = std::env::var("MUJOCO_LIB").expect("set MUJOCO_LIB");
    let panda_path = std::env::var("PANDA_XML").expect("set PANDA_XML");
    let panda_xml = std::path::Path::new(&panda_path);

    let rt = MujocoRuntime::load(lib_path).expect("load libmujoco.so.3.3.1");
    let mut base = rt.load_xml(panda_xml).expect("load Panda XML");
    // Advance base world 50 steps to a mid-motion state, then take a snapshot
    let mut init_ctrl = vec![0.0; base.nu];
    init_ctrl[1] = -0.3;
    init_ctrl[3] = -0.8;
    for _ in 0..50 {
        base.set_ctrl(&init_ctrl).expect("invalid state");
        base.step();
    }
    let snap = base.snapshot();
    let base_qpos = base.qpos();
    println!(
        "Base world snapshot taken at sim_t={:.3}s (state_len={})",
        base.time(),
        snap.len()
    );

    let specs = vec![
        BranchSpec {
            id: 0,
            label: "keep_action".into(),
            ctrl: vec![0.0, -0.3, 0.0, -0.8, 0.0, 0.0, 0.0],
            steps: 250,
        },
        BranchSpec {
            id: 1,
            label: "slow_approach".into(),
            ctrl: vec![0.0, -0.1, 0.0, -0.4, 0.0, 0.0, 0.0],
            steps: 250,
        },
        BranchSpec {
            id: 2,
            label: "yaw_left".into(),
            ctrl: vec![0.6, -0.3, 0.0, -0.8, 0.0, 0.0, 0.0],
            steps: 250,
        },
        BranchSpec {
            id: 3,
            label: "yaw_right".into(),
            ctrl: vec![-0.6, -0.3, 0.0, -0.8, 0.0, 0.0, 0.0],
            steps: 250,
        },
        BranchSpec {
            id: 4,
            label: "lift_elbow".into(),
            ctrl: vec![0.0, -0.6, 0.0, -1.4, 0.0, 0.2, 0.0],
            steps: 250,
        },
        BranchSpec {
            id: 5,
            label: "wrist_roll_p".into(),
            ctrl: vec![0.0, -0.3, 0.3, -0.8, 0.5, 0.0, 0.4],
            steps: 250,
        },
        BranchSpec {
            id: 6,
            label: "wrist_roll_n".into(),
            ctrl: vec![0.0, -0.3, -0.3, -0.8, -0.5, 0.0, -0.4],
            steps: 250,
        },
        BranchSpec {
            id: 7,
            label: "safe_retreat".into(),
            ctrl: vec![0.0, 0.4, 0.0, -0.2, 0.0, 0.0, 0.0],
            steps: 250,
        },
    ];

    let t0 = Instant::now();
    let outcomes = simulate_branches_parallel(&rt, panda_xml, &snap, &base_qpos, &specs)
        .expect("parallel branch");
    let total_wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_steps: usize = specs.iter().map(|s| s.steps).sum();

    for o in &outcomes {
        println!(
            "  branch[{}] {:<14} | sim_t={:.3}s | delta_L2={:.4} rad | thread_wall={:.2} ms",
            o.id, o.label, o.final_sim_time, o.l2_delta_from_base, o.wall_ms
        );
    }
    let min_l2 = outcomes
        .iter()
        .map(|o| o.l2_delta_from_base)
        .fold(f64::INFINITY, f64::min);
    let max_l2 = outcomes
        .iter()
        .map(|o| o.l2_delta_from_base)
        .fold(0.0_f64, f64::max);
    assert_eq!(outcomes.len(), 8);
    assert!(max_l2 > min_l2 + 0.05, "branches should diverge cleanly");
    println!(
        "P1_1_BRANCH_8_WORLDS_OK: 8 worlds x 250 steps = {} steps in {:.2} ms ({:.0} steps/s)",
        total_steps,
        total_wall_ms,
        (total_steps as f64) / (total_wall_ms / 1000.0)
    );
}
