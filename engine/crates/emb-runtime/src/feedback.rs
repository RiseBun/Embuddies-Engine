//! Sampled force control for position actuators. No world parameters are read.
#[derive(Clone, Debug)]
pub struct ForceServo {
    axis: [f64; 3],
    gain: f64,
    preload: f64,
    ratio: f64,
    ceiling: f64,
    travel: f64,
    rate: f64,
    offset: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    pub normal: f64,
    pub shear: f64,
    pub requested: f64,
    pub offset: f64,
}
impl ForceServo {
    /// World-frame outward reaction direction, then [units/N, N, N/N, N, units, units/s].
    pub fn new(axis: [f64; 3], settings: [f64; 6]) -> Result<Self, &'static str> {
        let [gain, preload, ratio, ceiling, travel, rate] = settings;
        if !axis.iter().chain(&settings).all(|x| x.is_finite())
            || (axis.iter().map(|x| x * x).sum::<f64>() - 1.).abs() > 1e-8
            || gain <= 0.
            || preload <= 0.
            || ratio < 0.
            || ceiling < preload
            || travel <= 0.
            || rate <= 0.
        {
            return Err("invalid servo calibration");
        }
        Ok(Self {
            axis,
            gain,
            preload,
            ratio,
            ceiling,
            travel,
            rate,
            offset: 0.,
        })
    }
    /// Integrate force error with slew and travel limits. Disarming clears
    /// correction immediately so the servo cannot oppose planned release.
    pub fn update(
        &mut self,
        force: [f64; 3],
        dt: f64,
        armed: bool,
    ) -> Result<Reading, &'static str> {
        if !dt.is_finite() || dt <= 0. || !force.iter().all(|x| x.is_finite()) {
            return Err("invalid servo sample");
        }
        let signed: f64 = force.iter().zip(self.axis).map(|(f, n)| f * n).sum();
        let normal = signed.max(0.);
        let shear = force
            .iter()
            .zip(self.axis)
            .map(|(f, n)| (f - signed * n).powi(2))
            .sum::<f64>()
            .sqrt();
        let limit = self.rate * dt;
        if !signed.is_finite() || !shear.is_finite() || !limit.is_finite() {
            return Err("servo sample overflow");
        }
        let requested = if armed {
            (self.preload + self.ratio * shear).min(self.ceiling)
        } else {
            0.
        };
        self.offset = if armed {
            let delta = (self.gain * (requested - normal)).clamp(-limit, limit);
            (self.offset + delta).clamp(-self.travel, self.travel)
        } else {
            0.
        };
        Ok(Reading {
            normal,
            shear,
            requested,
            offset: self.offset,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn servo() {
        let mut s = ForceServo::new([0., -1., 0.], [0.001, 4., 2., 10., 0.003, 0.1]).unwrap();
        let a = s.update([3., -5., 4.], 0.01, true).unwrap();
        assert_eq!(
            (a.normal, a.shear, a.requested, a.offset),
            (5., 5., 10., 0.001)
        );
        for _ in 0..20 {
            s.update([0.; 3], 0.01, true).unwrap();
        }
        assert_eq!(s.offset, 0.003);
        assert!(s.update([0., -18., 0.], 0.01, true).unwrap().offset < 0.003);
        assert_eq!(s.update([0.; 3], 0.01, false).unwrap().offset, 0.);
        assert!(s.update([f64::NAN; 3], 0.01, true).is_err());
        assert!(ForceServo::new([1.; 3], [1.; 6]).is_err());
    }
}
