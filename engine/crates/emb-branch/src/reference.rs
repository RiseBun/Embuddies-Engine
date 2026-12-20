//! Multi-world snapshot branching & parallel counterfactual rollout engine.

use emb_physics::MujocoRuntime;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct BranchSpec {
    pub id: usize,
    pub label: String,
    pub ctrl: Vec<f64>,
    pub steps: usize,
}

#[derive(Debug, Clone)]
pub struct BranchOutcome {
    pub id: usize,
    pub label: String,
    pub final_sim_time: f64,
    pub final_qpos: Vec<f64>,
    pub l2_delta_from_base: f64,
    pub wall_ms: f64,
}

/// Fork `specs.len()` independent MuJoCo worlds from `base_snapshot` and simulate
/// all of them in parallel across CPU threads.
pub fn simulate_branches_parallel(
    rt: &MujocoRuntime,
    xml_path: &Path,
    base_snapshot: &emb_physics::Snapshot,
    base_qpos: &[f64],
    specs: &[BranchSpec],
) -> Result<Vec<BranchOutcome>, String> {
    let mut results: Vec<Result<BranchOutcome, String>> = Vec::with_capacity(specs.len());
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(specs.len());
        for spec in specs {
            handles.push(s.spawn(move || -> Result<BranchOutcome, String> {
                let mut sim = rt.load_xml(xml_path)?;
                sim.restore(base_snapshot)?;
                let t0 = Instant::now();
                for _ in 0..spec.steps {
                    sim.set_ctrl(&spec.ctrl)?;
                    sim.step();
                }
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let q = sim.qpos();
                let l2 = base_qpos
                    .iter()
                    .zip(q.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                Ok(BranchOutcome {
                    id: spec.id,
                    label: spec.label.clone(),
                    final_sim_time: sim.time(),
                    final_qpos: q,
                    l2_delta_from_base: l2,
                    wall_ms,
                })
            }));
        }
        for h in handles {
            results.push(
                h.join()
                    .unwrap_or_else(|_| Err("branch thread panicked".to_string())),
            );
        }
    });
    results.into_iter().collect()
}

#[path="pool.rs"]
mod pool;
pub use pool::BranchPool;
