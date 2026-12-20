//! Contact-only six-axis transducers. Inputs refer to authored parts,
//! never to individual convex cells or the identity of a grasp target.
use super::{add, basis, cross, dot, mul, sub, Contact, World, Wrench, R, V};

pub struct Sensor {
    parts: Vec<usize>,
    origin: V,
    axes: R,
}

impl Sensor {
    pub fn device_frame(&self) -> Result<super::SensorFrame, &'static str> {
        let mut mask = [0u64; super::MAX_COLLIDERS / 64];
        for &i in &self.parts {
            if i >= super::MAX_COLLIDERS {
                return Err("device sensor part out of range");
            }
            mask[i / 64] |= 1u64 << (i % 64);
        }
        Ok(super::SensorFrame {
            mask,
            origin: self.origin,
            axes: self.axes,
        })
    }

    pub fn new(
        mut parts: Vec<usize>,
        count: usize,
        origin: V,
        q: [f64; 4],
    ) -> Result<Self, &'static str> {
        parts.sort_unstable();
        if parts.is_empty()
            || parts.iter().any(|&p| p >= count)
            || parts.windows(2).any(|w| w[0] == w[1])
            || !origin.iter().chain(&q).all(|x| x.is_finite())
            || (q.iter().map(|x| x * x).sum::<f64>() - 1.).abs() > 1e-10
        {
            return Err("expected unique part indices, finite origin and unit sensor quaternion");
        }
        Ok(Self {
            parts,
            origin,
            axes: basis(q),
        })
    }
    pub fn read(&self, contacts: &[Contact], dt: f64) -> Result<Wrench, &'static str> {
        if !dt.is_finite() || dt <= 0. {
            return Err("invalid sampling interval");
        }
        let mut force = [0.; 3];
        let mut torque = [0.; 3];
        for c in contacts {
            let a = self.parts.binary_search(&c.a).is_ok();
            let b = self.parts.binary_search(&c.b).is_ok();
            // Internal reactions cancel, including their moments.
            if a == b {
                continue;
            }
            let impulse = mul(c.impulse, if b { 1. } else { -1. });
            force = add(force, impulse);
            torque = add(torque, cross(sub(c.point, self.origin), impulse));
        }
        let w: [f64; 6] =
            std::array::from_fn(|i| dot(self.axes[i % 3], if i < 3 { force } else { torque }) / dt);
        if !w.iter().all(|x| x.is_finite()) {
            return Err("nonfinite sensor output");
        }
        Ok(w)
    }
}

impl World {
    pub fn sense(&self, sensors: &[Sensor]) -> Result<Vec<Wrench>, &'static str> {
        sensors
            .iter()
            .map(|s| s.read(&self.contacts, self.model.timestep()))
            .collect()
    }
}

/// Absolute shear / compressive load at a parallel-jaw pair. Both pads
/// must be loaded. Each local +X denotes the outward force on that jaw.
pub fn shear_ratio(pads: [Wrench; 2], floor: f64) -> Result<Option<f64>, &'static str> {
    if !(floor.is_finite() && floor > 0.) || !pads.iter().flatten().all(|x| x.is_finite()) {
        return Err("invalid pad sample or normal force floor");
    }
    if pads.iter().any(|p| p[0] < floor) {
        return Ok(None);
    }
    let mut ratio = 0.0_f64;
    for pad in pads {
        let r = pad[1].hypot(pad[2]) / pad[0];
        if !r.is_finite() {
            return Err("pad ratio overflow");
        }
        ratio = ratio.max(r)
    }
    Ok(Some(ratio))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frame_sign_lever_and_cancellation() {
        let c = Contact {
            a: 0,
            b: 1,
            point: [2., 0., 0.],
            normal: [0., 1., 0.],
            impulse: [0., 0.02, 0.],
            depth: 0.,
        };
        let hits = [c];
        let read = |parts, q| {
            Sensor::new(parts, 2, [1., 0., 0.], q)
                .unwrap()
                .read(&hits, 0.01)
                .unwrap()
        };
        let id = [1., 0., 0., 0.];
        assert_eq!(read(vec![0], id), [0., -2., 0., 0., 0., -2.]);
        assert_eq!(read(vec![1], id), [0., 2., 0., 0., 0., 2.]);
        assert_eq!(read(vec![1, 0], id), [0.; 6]);
        let h = 0.5_f64.sqrt();
        let out = read(vec![1], [h, 0., 0., h]);
        assert!((out[0] - 2.).abs() < 1e-12 && out[1].abs() < 1e-12 && out[5] == 2.);
        assert!(Sensor::new(vec![0, 0], 2, [0.; 3], id).is_err());
        assert!(Sensor::new(vec![1], 2, [0.; 3], [0.; 4]).is_err());
    }
    #[test]
    fn bilateral_threshold() {
        let pad = [10., 3., 4., 0., 0., 0.];
        assert_eq!(shear_ratio([pad, pad], 0.1), Ok(Some(0.5)));
        assert_eq!(shear_ratio([pad, [0.; 6]], 0.1), Ok(None));
        assert!(shear_ratio([pad, pad], 0.).is_err());
    }
}
