//! Compare the terminal control window against per-world goals.
//! All inputs use the same normalized joint space, ordered [tick, world, axis].
#[derive(Debug, PartialEq)]
pub struct Tracking {
    pub held: Vec<bool>,
    pub mae: f64,
    pub peak: Vec<f64>,
}
pub fn tracking(
    states: &[f64],
    goals: &[f64],
    width: usize,
    ticks: usize,
    tolerance: f64,
) -> Result<Tracking, &'static str> {
    if width == 0
        || ticks == 0
        || goals.is_empty()
        || goals.len() % width != 0
        || goals.len().checked_mul(ticks) != Some(states.len())
        || !tolerance.is_finite()
        || tolerance <= 0.0
    {
        return Err("invalid tracking dimensions or tolerance");
    }
    let mut peak = vec![0.0f64; goals.len() / width];
    let mut mae = 0.0;
    for (t, frame) in states.chunks_exact(goals.len()).enumerate() {
        for (i, (q, target)) in frame.iter().zip(goals).enumerate() {
            let e = (q - target).abs();
            if !e.is_finite() {
                return Err("nonfinite tracking sample");
            }
            peak[i / width] = peak[i / width].max(e);
            if t == ticks - 1 {
                mae += e / goals.len() as f64;
            }
        }
    }
    if !mae.is_finite() {
        return Err("tracking overflow");
    }
    Ok(Tracking {
        held: peak.iter().map(|v| *v < tolerance).collect(),
        mae,
        peak,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transient_boundary_fails_only_its_world() {
        let result = tracking(
            &[0.0, 0.125, 1.0, 1.0, 0.0, 0.0, 1.0625, 1.0],
            &[0.0, 0.0, 1.0, 1.0],
            2,
            2,
            0.125,
        )
        .unwrap();
        assert_eq!(result.held, [false, true]);
        assert_eq!(result.mae, 0.015625);
        assert_eq!(result.peak, [0.125, 0.0625]);
    }
    #[test]
    fn reject_malformed() {
        for (s, g, n, t) in [
            (&[0.0][..], &[0.0][..], 0, 1),
            (&[0.0], &[0.0], 1, 0),
            (&[f64::NAN], &[0.0], 1, 1),
            (&[0.0], &[0.0], 1, 2),
            (&[0.0], &[0.0], 2, 1),
        ] {
            assert!(tracking(s, g, n, t, 0.1).is_err());
        }
    }
}
