// Shared by the host and the standalone no_std NVPTX crate.
#[inline(always)]
pub fn score_joint(q: f32, v: f32, goal: f32) -> (f32, bool) {
    let delta = q - goal;
    (delta * delta + 0.02 * v * v, delta.abs() < 0.1)
}
