//! Configuration-specific articulated inertia. Physical coordinates before
//! servo damping, follower projection, bilateral constraints and contacts.
use super::*;

/// Borrow the model's symbolic pattern. Numeric values belong to this pose.
pub struct MassOperator<'a> {
    pattern: &'a MassPattern,
    n: usize,
    values: Vec<f64>,
    factor: Vec<f64>,
}
impl Model {
    /// Adapted from MuJoCo 3.3.1 engine_setconst.c. The joint-space
    /// stiffness already includes gear squared, so the transmission
    /// factors cancel when converting the reflected damping back.
    pub fn with_damping_ratios(mut self, ratios: &[(usize, f64)]) -> Result<Self, &'static str> {
        if ratios.is_empty() {
            return Ok(self);
        }
        let mut mass = vec![0.; self.links.len()];
        for (i, j, x) in self.mass_operator(&self.zero().q)?.entries() {
            if i == j {
                mass[i] = x;
            }
        }
        for &(i, r) in ratios {
            let l = self.links.get_mut(i).ok_or("unknown servo axis")?;
            if !r.is_finite() || r < 0. || l.kd != 0. {
                return Err("invalid servo damping ratio");
            }
            l.kd = 2. * r * (mass[i] * l.kp).sqrt();
            if !l.kd.is_finite() {
                return Err("invalid servo damping");
            }
        }
        Ok(self)
    }
    pub fn mass_operator(&self, q: &[f64]) -> Result<MassOperator<'_>, &'static str> {
        let n = self.links.len();
        if q.len() != n || !q.iter().all(|x| x.is_finite()) {
            return Err("invalid articulated position");
        }
        let mut values = vec![0.; self.pattern.words];
        self.equations().assemble(
            q,
            &vec![0.; n],
            &mut vec![self.root(); n],
            &mut values,
            &mut vec![0.; n],
        );
        let mut factor = values.clone();
        self.pattern.factor(&mut factor, n)?;
        Ok(MassOperator {
            pattern: &self.pattern,
            n,
            values,
            factor,
        })
    }
}
impl contact::World {
    pub fn mass_operator(&self, q: &[f64]) -> Result<MassOperator<'_>, &'static str> {
        self.model.mass_operator(q)
    }
}
impl MassOperator<'_> {
    /// Lower triangle, including structural zeros, in ascending column order.
    pub fn entries(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        (0..self.n).flat_map(move |i| {
            let mut cols = self.pattern.columns[i];
            let mut offset = self.pattern.start[i] as usize;
            core::iter::from_fn(move || {
                if cols == 0 {
                    return None;
                }
                let j = cols.trailing_zeros() as usize;
                cols &= cols - 1;
                let x = self.values[offset];
                offset += 1;
                Some((i, j, x))
            })
        })
    }
    fn check(&self, x: &[f64]) -> Result<(), &'static str> {
        if x.len() != self.n || !x.iter().all(|v| v.is_finite()) {
            return Err("invalid mass vector");
        }
        Ok(())
    }
    pub fn multiply(&self, x: &[f64]) -> Result<Vec<f64>, &'static str> {
        self.check(x)?;
        let mut y = vec![0.; self.n];
        for (i, j, a) in self.entries() {
            y[i] += a * x[j];
            if i != j {
                y[j] += a * x[i];
            }
        }
        self.check(&y)?;
        Ok(y)
    }
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, &'static str> {
        self.check(rhs)?;
        let mut y = rhs.to_vec();
        self.pattern.apply(&self.factor, &mut y);
        self.check(&y)?;
        Ok(y)
    }
    /// D^-1/2 L^-T rhs, so its squared norm equals rhs^T M^-1 rhs.
    pub fn solve_half(&self, rhs: &[f64]) -> Result<Vec<f64>, &'static str> {
        self.check(rhs)?;
        let mut y = rhs.to_vec();
        self.pattern.transpose_solve(&self.factor, &mut y);
        for (i, v) in y.iter_mut().enumerate() {
            *v /= self.factor[self.pattern.diagonal(i)].sqrt();
        }
        self.check(&y)?;
        Ok(y)
    }
}
