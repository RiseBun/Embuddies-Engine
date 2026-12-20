//! Binary tactile imitation. Identical inference on Rust host and NVPTX.
//! Model layout: six centers, six inverse scales, 16 rows of six input
//! weights plus bias, 16 output weights, output bias. No world state.
use super::Wrench;
const D: usize = 6;
const H: usize = 16;
const OUT: usize = 2 * D + H * (D + 1);
pub const WORDS: usize = OUT + H + 1;
pub type Weights = [f64; WORDS];

#[cfg(not(target_arch = "nvptx64"))]
pub fn validate(data: &[f64]) -> Result<&Weights, &'static str> {
    let w: &Weights = data
        .try_into()
        .map_err(|_| "expected 141 tactile parameters")?;
    if !w.iter().all(|v| v.is_finite()) || w[D..2 * D].iter().any(|&x| x <= 0.) {
        return Err("invalid tactile parameters or scales");
    }
    Ok(w)
}
fn features(w: &Weights, pads: [Wrench; 2]) -> [f64; D] {
    core::array::from_fn(|j| (pads[j / 3][j % 3] - w[j]) * w[D + j])
}
fn forward(w: &Weights, x: [f64; D]) -> Option<([f64; H], f64)> {
    let mut hidden = [0.; H];
    let mut y = w[WORDS - 1];
    for i in 0..H {
        let b = 2 * D + i * (D + 1);
        let mut z = w[b + D];
        for j in 0..D {
            z += x[j] * w[b + j]
        }
        if !z.is_finite() {
            return None;
        }
        hidden[i] = z.max(0.);
        y += hidden[i] * w[OUT + i];
    }
    if y.is_finite() {
        Some((hidden, y))
    } else {
        None
    }
}
pub fn score(w: &Weights, pads: [Wrench; 2]) -> Option<f64> {
    if !pads.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    forward(w, features(w, pads)).map(|(_, y)| y)
}
pub fn streak(w: &Weights, pads: [Wrench; 2], previous: u32) -> Option<u32> {
    Some(if score(w, pads)? >= 0. {
        previous.saturating_add(1)
    } else {
        0
    })
}

/// Deterministic full-batch Adam on class-balanced binary cross entropy.
/// Standardization statistics come from the supplied training set only.
#[cfg(not(target_arch = "nvptx64"))]
pub fn fit(
    rows: &[[Wrench; 2]],
    labels: &[bool],
    epochs: usize,
    seed: u64,
) -> Result<Weights, &'static str> {
    let n = rows.len();
    let positives = labels.iter().filter(|&&y| y).count();
    if n != labels.len()
        || positives == 0
        || positives == n
        || !(1..=4096).contains(&epochs)
        || n > 10_000_000 / epochs
        || !rows.iter().flatten().flatten().all(|v| v.is_finite())
    {
        return Err("expected finite paired observations, both classes and valid training budget");
    }
    let mut w = [0.; WORDS];
    let mut constant = [false; D];
    for j in 0..D {
        let value = |r: &[Wrench; 2]| r[j / 3][j % 3];
        w[j] = rows.iter().map(value).sum::<f64>() / n as f64;
        let var = rows.iter().map(|r| (value(r) - w[j]).powi(2)).sum::<f64>() / n as f64;
        if !var.is_finite() {
            return Err("invalid force variance");
        }
        // A constant channel has no training signal. Do not let a random
        // initial weight amplify tiny deviations during deployment.
        constant[j] = var <= 1e-16;
        w[D + j] = if constant[j] {
            1.
        } else {
            1. / var.sqrt().max(1e-4)
        };
    }
    let inputs: Vec<_> = rows.iter().map(|&r| features(&w, r)).collect();
    let mut state = seed;
    for p in &mut w[2 * D..] {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *p = ((state >> 32) as u32 as f64 / 4294967296. - 0.5) * 0.8;
    }
    for i in 0..H {
        for j in 0..D {
            if constant[j] {
                w[2 * D + i * (D + 1) + j] = 0.;
            }
        }
    }
    let (mut m, mut v) = ([0.; WORDS], [0.; WORDS]);
    for epoch in 1..=epochs {
        let mut g = [0.; WORDS];
        for (&x, &label) in inputs.iter().zip(labels) {
            let (h, y) = forward(&w, x).ok_or("nonfinite training activation")?;
            let sig = 1. / (1. + (-y).exp());
            let dy = if label {
                (sig - 1.) * 0.5 / positives as f64
            } else {
                sig * 0.5 / (n - positives) as f64
            };
            g[WORDS - 1] += dy;
            for i in 0..H {
                if h[i] == 0. {
                    continue;
                }
                g[OUT + i] += dy * h[i];
                let dz = dy * w[OUT + i];
                let b = 2 * D + i * (D + 1);
                for j in 0..D {
                    if !constant[j] {
                        g[b + j] += dz * x[j]
                    }
                }
                g[b + D] += dz;
            }
        }
        let rate =
            0.01 * (1. - 0.999_f64.powi(epoch as i32)).sqrt() / (1. - 0.9_f64.powi(epoch as i32));
        for j in 2 * D..WORDS {
            m[j] = 0.9 * m[j] + 0.1 * g[j];
            v[j] = 0.999 * v[j] + 0.001 * g[j] * g[j];
            if !v[j].is_finite() {
                return Err("nonfinite gradient");
            }
            w[j] -= rate * m[j] / (v[j].sqrt() + 1e-8);
        }
    }
    validate(&w)?;
    Ok(w)
}

#[cfg(all(test, not(target_arch = "nvptx64")))]
mod tests {
    use super::*;
    #[test]
    fn two_sided_shear_ignores_moment() {
        let mut data = Vec::new();
        let mut labels = Vec::new();
        for i in -30i32..=30 {
            data.push([[4., i as f64 / 10., 0., 0., 0., 0.]; 2]);
            labels.push(i.abs() >= 20);
        }
        let w = fit(&data, &labels, 300, 12).unwrap();
        assert_eq!(w, fit(&data, &labels, 300, 12).unwrap());
        for i in [-2.9, -0.3, 0., 1., 2.8] {
            assert_eq!(
                streak(&w, [[4., i, 0., 1., 2., 3.]; 2], 0),
                Some((i.abs() > 2.) as u32)
            );
        }
        assert!(fit(&data, &[true; 61], 10, 1).is_err());
        assert!(fit(&data, &labels, 0, 1).is_err());
        assert!(validate(&[0.; WORDS]).is_err());
        assert!(score(&w, [[f64::NAN; 6]; 2]).is_none());
    }
}
