use emb_geometry::{generate_sculta_mug_for_mujoco, MugSpec};
use emb_physics::MujocoRuntime;
use std::path::Path;
use std::time::Instant;

fn main() {
    let sculta = std::env::var("SCULTA").expect("set SCULTA");
    let sculta_bin = Path::new(&sculta);
    let lib_path = std::env::var("MUJOCO_LIB").expect("set MUJOCO_LIB");
    let panda_path = std::env::var("PANDA_XML").expect("set PANDA_XML");
    let panda_xml = std::path::Path::new(&panda_path);
    let out_dir = Path::new("/tmp/sculta_mujoco_demo");

    let t0 = Instant::now();
    let asset = generate_sculta_mug_for_mujoco(sculta_bin, out_dir, &MugSpec::default(), panda_xml)
        .expect("generate Sculta mug + MJCF");
    let gen_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Sculta->MJCF generated in {:.2} ms: obj={} mass={:.3} kg",
        gen_ms,
        asset.obj_path.display(),
        asset.estimated_mass_kg
    );

    let rt = MujocoRuntime::load(lib_path).expect("load libmujoco");
    let mut sim = rt
        .load_xml(&asset.mjcf_path)
        .expect("load panda_sculta_mug.xml");
    println!(
        "Loaded Sculta+Robot scene into MuJoCo {}: nq={} nv={} nu={}",
        rt.version(),
        sim.nq,
        sim.nv,
        sim.nu
    );

    let q_init = sim.qpos();
    let t_sim = Instant::now();
    for step in 0..300 {
        let mut ctrl = if step < 150 {
            vec![0.0, 2.5, -1.5]
        } else {
            vec![0.5, 1.5, -0.5]
        };
        ctrl.resize(sim.nu, 0.);
        sim.set_ctrl(&ctrl).expect("invalid state");
        sim.step();
    }
    let sim_ms = t_sim.elapsed().as_secs_f64() * 1000.0;
    let q_final = sim.qpos();
    // Freejoint qpos[0..3] is mug (x, y, z) on table (table top z = 0)
    println!(
        "Mug settled pos: ({:.4}, {:.4}, {:.4}) -> ({:.4}, {:.4}, {:.4})",
        q_init[0], q_init[1], q_init[2], q_final[0], q_final[1], q_final[2]
    );
    println!(
        "Arm joints final: ({:.4}, {:.4}, {:.4}) after 300 steps in {:.2} ms",
        q_final[7], q_final[8], q_final[9], sim_ms
    );
    assert!(
        q_final[2].abs() < 0.005,
        "Mug should rest stably on tabletop"
    );
    assert!(
        q_final[8].abs() > 0.05,
        "Robot arm joints should move toward mug"
    );
    println!("P1_2_SCULTA_MUJOCO_BRIDGE_OK");
}
