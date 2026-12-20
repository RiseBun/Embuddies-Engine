// Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Modified from engine_core_smooth.c: mj_factorI and mj_solveLD.
// Each row contains the ancestor chain in ascending order, then its diagonal.
use super::R;
pub(super) struct Factor {
    rows: Vec<Vec<usize>>,
    values: Vec<Vec<f64>>,
    inv: Vec<f64>,
}
impl Factor {
    pub(super) fn new(parent: &[Option<usize>], mass: &[Vec<f64>]) -> R<Self> {
        let n = parent.len();
        let mut rows: Vec<Vec<usize>> = Vec::with_capacity(n);
        let mut values: Vec<Vec<f64>> = Vec::with_capacity(n);
        for i in 0..n {
            let mut row = parent[i].map(|p| rows[p].clone()).unwrap_or_default();
            row.push(i);
            values.push(row.iter().map(|&j| mass[i][j]).collect());
            rows.push(row)
        }
        let mut inv = vec![0.; n];
        for k in (0..n).rev() {
            let d = rows[k].len() - 1;
            let pivot = values[k][d];
            if !pivot.is_finite() || pivot <= 0. {
                return Err("nonpositive inertia");
            }
            inv[k] = 1. / pivot;
            let (before, after) = values.split_at_mut(k);
            let row = &mut after[0];
            for adr in (0..d).rev() {
                let i = rows[k][adr];
                let tmp = row[adr] * inv[k];
                for (a, b) in before[i].iter_mut().zip(row.iter()) {
                    *a -= tmp * b
                }
                row[adr] = tmp;
            }
        }
        Ok(Self { rows, values, inv })
    }
    pub(super) fn solve(&self, mut x: Vec<f64>) -> R<Vec<f64>> {
        for i in (0..x.len()).rev() {
            let xi = x[i];
            for k in 0..self.rows[i].len() - 1 {
                x[self.rows[i][k]] -= self.values[i][k] * xi
            }
        }
        for (v, d) in x.iter_mut().zip(&self.inv) {
            *v *= d
        }
        for i in 0..x.len() {
            let mut sum = 0.;
            for k in 0..self.rows[i].len() - 1 {
                sum += self.values[i][k] * x[self.rows[i][k]]
            }
            x[i] -= sum
        }
        if x.iter().any(|a| !a.is_finite()) {
            return Err("nonfinite acceleration");
        }
        Ok(x)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn branching_tree() {
        let m = vec![vec![4., 1., 2.], vec![1., 2., 0.], vec![2., 0., 3.]];
        let f = Factor::new(&[None, Some(0), Some(0)], &m).unwrap();
        for rhs in [vec![1., 2., 3.], vec![-1., 0., 1.]] {
            let x = f.solve(rhs.clone()).unwrap();
            for (row, b) in m.iter().zip(rhs) {
                assert!((super::super::dot(row, &x) - b).abs() < 1e-13)
            }
        }
    }
    #[test]
    fn reject_singular() {
        assert!(Factor::new(&[None], &[vec![0.]]).is_err())
    }
}
