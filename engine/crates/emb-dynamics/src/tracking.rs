// Shared by the host and the standalone no_std NVPTX crate.
#[inline(always)]
pub fn score_joint(q: f32, v: f32, goal: f32) -> (f32, bool) {
    let delta = q - goal;
    (delta * delta + 0.02 * v * v, delta.abs() < 0.1)
}

/// Map a squashed latent action to a normalized servo target. The PPO
/// density always uses the latent sample, before this deterministic map.
#[inline(always)]
pub fn tracking_command(goal: f64, action: f64, residual: bool) -> f64 {
    if residual {
        (goal + 0.2 * action).clamp(-1., 1.)
    } else {
        action
    }
}
