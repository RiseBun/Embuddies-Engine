//! Time-indexed behavioral cloning. Each phase fits a local affine control law
//! with ridge regularization. There is no world state or task oracle here.
type R<T> = Result<T, &'static str>;

#[derive(Debug)]
pub struct Phase {
    input: usize,
    output: usize,
    // Input mean and scale followed by one [low, mean, high, weights...] per output.
    parameters: Vec<f64>,
}
impl Phase {
    pub fn parameters(&self) -> &[f64] {
        &self.parameters
    }
    pub fn decode(input: usize, output: usize, parameters: Vec<f64>) -> R<Self> {
        if !(1..=256).contains(&input)
            || !(1..=64).contains(&output)
            || parameters.len() != 2 * input + output * (input + 3)
            || !parameters.iter().all(|x| x.is_finite())
            || parameters[input..2 * input].iter().any(|&v| v <= 0.)
            || parameters[2 * input..]
                .chunks_exact(input + 3)
                .any(|p| p[0] > p[1] || p[1] > p[2])
        {
            return Err("invalid phase parameters");
        }
        Ok(Self {
            input,
            output,
            parameters,
        })
    }
    pub fn predict(&self, x: &[f64]) -> R<Vec<f64>> {
        let n = self.input;
        if x.len() != n || !x.iter().all(|x| x.is_finite()) {
            return Err("invalid features");
        }
        let p = &self.parameters;
        let mut out = Vec::with_capacity(self.output);
        for row in p[2 * n..].chunks_exact(n + 3) {
            let mut value = row[1];
            for j in 0..n {
                value += row[3 + j] * ((x[j] - p[j]) / p[n + j]).clamp(-5., 5.);
            }
            if !value.is_finite() {
                return Err("prediction overflow");
            }
            out.push(value.clamp(row[0], row[2]));
        }
        Ok(out)
    }
    pub fn fit(samples: &[(Vec<f64>, Vec<f64>)], lambda: f64) -> R<Self> {
        if samples.len() < 2 || !lambda.is_finite() || lambda <= 0. {
            return Err("invalid training settings");
        }
        let n = samples[0].0.len();
        let m = samples[0].1.len();
        if !(1..=256).contains(&n)
            || !(1..=64).contains(&m)
            || samples.iter().any(|(x, y)| {
                x.len() != n || y.len() != m || !x.iter().chain(y).all(|v| v.is_finite())
            })
        {
            return Err("bad demonstration dimensions");
        }
        let count = samples.len() as f64;
        let mut p = vec![0.; 2 * n];
        for (x, _) in samples {
            for i in 0..n {
                p[i] += x[i] / count;
            }
        }
        for (x, _) in samples {
            for i in 0..n {
                p[n + i] += (x[i] - p[i]).powi(2) / count;
            }
        }
        for v in &mut p[n..] {
            *v = v.sqrt().max(1e-6);
        }
        for k in 0..m {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            let mut mean = 0.;
            for (_, y) in samples {
                lo = lo.min(y[k]);
                hi = hi.max(y[k]);
                mean += y[k] / count;
            }
            p.extend([lo, mean.clamp(lo, hi), hi]);
            p.resize(p.len() + n, 0.);
        }
        let mut a = vec![0.; n * n];
        let mut z = vec![0.; n];
        for (x, y) in samples {
            for i in 0..n {
                z[i] = (x[i] - p[i]) / p[n + i];
                for j in 0..=i {
                    a[i * n + j] += z[i] * z[j] / count;
                }
            }
            for (row, target) in p[2 * n..].chunks_exact_mut(n + 3).zip(y) {
                for i in 0..n {
                    row[i + 3] += z[i] * (target - row[1]) / count;
                }
            }
        }
        // Cholesky decomposition of the regularized covariance, shared by all joints.
        for i in 0..n {
            a[i * n + i] += lambda;
            for j in 0..=i {
                let mut v = a[i * n + j];
                for k in 0..j {
                    v -= a[i * n + k] * a[j * n + k];
                }
                if !v.is_finite() || (j == i && v <= 0.) {
                    return Err("ill-conditioned training set");
                }
                a[i * n + j] = if i == j { v.sqrt() } else { v / a[j * n + j] };
            }
        }
        for row in p[2 * n..].chunks_exact_mut(n + 3) {
            let w = &mut row[3..];
            for i in 0..n {
                for j in 0..i {
                    w[i] -= a[i * n + j] * w[j];
                }
                w[i] /= a[i * n + i];
            }
            for i in (0..n).rev() {
                for j in i + 1..n {
                    w[i] -= a[j * n + i] * w[j];
                }
                w[i] /= a[i * n + i];
            }
        }
        Self::decode(n, m, p)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn singular_and_bounded() {
        let samples: Vec<_> = (-4..=4)
            .map(|i| {
                let x = i as f64;
                (vec![x, x, 1.], vec![2. * x + 1., 0.])
            })
            .collect();
        let model = Phase::fit(&samples, 0.000001).unwrap();
        let y = model.predict(&[1., 1., 1.]).unwrap();
        assert!((y[0] - 3.).abs() < 0.00001);
        assert_eq!(model.predict(&[800., 800., 1.]).unwrap(), vec![9., 0.]);
        assert!(model.predict(&[0., 0., f64::NAN]).is_err());
        assert!(Phase::decode(3, 2, vec![0.; 18]).is_err());
        assert!(Phase::fit(&samples[..1], 0.1).is_err());
    }
}
