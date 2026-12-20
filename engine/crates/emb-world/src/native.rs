//! Canonical coordinates for the native runtime, snapshots and predictors.
pub use emb_dynamics::contact::{PartInterval, World};
pub use emb_dynamics::session::{Session, Snapshot};

/// Drives first, then each free assembly's centre of mass and quaternion.
/// Angular velocity is in world coordinates.
pub fn coordinates(w: &World) -> (Vec<f64>, Vec<f64>) {
    let mut q = w.state.q.clone();
    let mut v = w.state.v.clone();
    for body in w.bodies().iter().filter(|b| b.mass > 0.) {
        q.extend(body.p);
        q.extend(body.quat);
        v.extend(body.v);
        v.extend(body.w);
    }
    (q, v)
}

#[derive(Clone, Default)]
pub struct ContactMetrics {
    pub peak_impulse: f64,
    pub peak_depth: f64,
    pub contact_steps: usize,
}
impl ContactMetrics {
    pub fn sample(&mut self, w: &World) {
        self.contact_steps += usize::from(!w.contacts.is_empty());
        for c in &w.contacts {
            self.peak_depth = self.peak_depth.max(c.depth);
            let [x, y, z] = c.impulse;
            self.peak_impulse = self.peak_impulse.max(x.hypot(y).hypot(z));
        }
    }
}
