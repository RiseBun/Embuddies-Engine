// Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Reverse sparse Cholesky and back-substitution from engine_util_solve.c.
// Partition the symmetric Newton system by its actual nonzero graph.
use super::R;
use std::collections::BTreeMap;
fn islands(h: &[Vec<f64>]) -> Vec<Vec<usize>> {
    let mut visited = vec![false; h.len()];
    let mut result = Vec::new();
    for start in 0..h.len() {
        if visited[start] {
            continue;
        }
        let mut group = vec![start];
        visited[start] = true;
        let mut k = 0;
        while k < group.len() {
            let i = group[k];
            k += 1;
            for j in 0..h.len() {
                if !visited[j] && (h[i][j] != 0. || h[j][i] != 0.) {
                    visited[j] = true;
                    group.push(j)
                }
            }
        }
        group.sort_unstable();
        result.push(group);
    }
    result
}
fn block(h: &[Vec<f64>], b: &[f64], indices: &[usize]) -> R<Vec<f64>> {
    let n = indices.len();
    let mut a: Vec<BTreeMap<usize, f64>> = indices
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            (0..=i)
                .filter_map(|j| {
                    let v = h[r][indices[j]];
                    if i == j || v != 0. {
                        Some((j, v))
                    } else {
                        None
                    }
                })
                .collect()
        })
        .collect();
    let mut x: Vec<_> = indices.iter().map(|&i| b[i]).collect();
    for i in (0..n).rev() {
        let (before, rest) = a.split_at_mut(i);
        let row = &mut rest[0];
        let d = row[&i];
        if d <= 0. || !d.is_finite() {
            return Err("Newton Hessian is not positive definite");
        }
        let pivot = d.sqrt();
        row.insert(i, pivot);
        for (_, v) in row.range_mut(..i) {
            *v /= pivot
        }
        for (&j, &v) in row.range(..i) {
            for (&k, &u) in row.range(..=j) {
                *before[j].entry(k).or_default() -= v * u
            }
        }
        x[i] /= pivot;
        for (&j, &v) in row.range(..i) {
            x[j] -= x[i] * v
        }
    }
    for i in 0..n {
        let row = &a[i];
        let y: f64 = row.range(..i).map(|(&j, &v)| x[j] * v).sum();
        x[i] = (x[i] - y) / row[&i]
    }
    Ok(x)
}
pub(super) fn solve(h: &[Vec<f64>], b: &[f64]) -> R<Vec<f64>> {
    let groups = islands(h);
    let mut out = vec![0.; b.len()];
    let workers = if b.len() >= 64 && groups.len() > 1 {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8)
            .min(groups.len())
    } else {
        1
    };
    if workers == 1 {
        for group in groups {
            let x = block(h, b, &group)?;
            for (i, v) in group.into_iter().zip(x) {
                out[i] = v
            }
        }
    } else {
        std::thread::scope(|scope| -> R<()> {
            let mut handles = vec![];
            for part in groups.chunks(groups.len().div_ceil(workers)) {
                handles.push(scope.spawn(move || -> R<Vec<(usize, f64)>> {
                    let mut rows = Vec::new();
                    for g in part {
                        rows.extend(g.iter().copied().zip(block(h, b, g)?))
                    }
                    Ok(rows)
                }));
            }
            for job in handles {
                for (i, v) in job.join().map_err(|_| "Newton worker failed")?? {
                    out[i] = v
                }
            }
            Ok(())
        })?;
    }
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disconnected_fill() {
        let mut h = vec![vec![0.; 96]; 96];
        for i in 0..96 {
            h[i][i] = 4.;
            if i % 3 == 2 {
                for j in i - 2..i {
                    h[i][j] = 1.;
                    h[j][i] = 1.;
                }
            }
        }
        assert_eq!(islands(&h).len(), 32);
        let b: Vec<_> = (0..96).map(|i| i as f64).collect();
        let x = solve(&h, &b).unwrap();
        for (row, y) in h.iter().zip(b) {
            assert!((super::super::dot(row, &x) - y).abs() < 1e-12)
        }
    }
}
