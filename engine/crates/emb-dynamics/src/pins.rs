// Point-to-point bilateral constraints, shared between CPU and NVPTX.
// Each endpoint is a local link anchor; a missing second link denotes world space.
const MAX_PINS: usize = 4;
#[derive(Clone, Copy, Default, Debug)]
pub struct Pin {
    pub a: usize,
    pub b: Option<usize>,
    pub local_a: V,
    pub local_b: V,
}
#[derive(Clone, Copy)]
struct Block {
    jac: [[f64; STOP_CAPACITY]; 3],
    response: [[f64; STOP_CAPACITY]; 3],
    matrix: [f64; 9],
    bias: V,
}
impl Block {
    const EMPTY: Self = Self {
        jac: [[0.; STOP_CAPACITY]; 3],
        response: [[0.; STOP_CAPACITY]; 3],
        matrix: [0.; 9],
        bias: [0.; 3],
    };
    fn prepare(
        &mut self,
        p: &Pin,
        m: &Equations,
        f: &[Frame],
        l: &[f64],
    ) -> Result<(), &'static str> {
        let n = f.len();
        let mut err = [0.; 3];
        for (mut link, point, sign) in [(Some(p.a), p.local_a, 1.), (p.b, p.local_b, -1.)] {
            let x = if let Some(i) = link {
                add(f[i].p, rotate(f[i].r, point))
            } else {
                point
            };
            err = add(err, mul(x, sign));
            while let Some(i) = link {
                let j = &m.links[i];
                let axis = if j.slide {
                    f[i].axis
                } else {
                    cross(f[i].axis, sub(x, f[i].p))
                };
                for k in 0..3 {
                    self.jac[k][j.coupled.unwrap_or(i)] += sign * axis[k];
                }
                link = j.parent;
            }
        }
        self.bias = mul(err, 0.2 / m.dt);
        for k in 0..3 {
            let mut rhs = vec![0.; n];
            for j in 0..n {
                rhs[j] = self.jac[k][j];
            }
            let r = backsolve(l, rhs);
            for j in 0..n {
                self.response[k][j] = r[j];
            }
            for i in 0..3 {
                for j in 0..n {
                    self.matrix[3 * i + k] += self.jac[i][j] * r[j];
                }
            }
        }
        // Regularize unused directions (e.g. the out-of-plane row of a four-bar).
        let scale = self.matrix[0].max(self.matrix[4]).max(self.matrix[8]);
        if !scale.is_finite() {
            return Err("invalid pin inertia");
        }
        for i in 0..3 {
            self.matrix[i * 4] += scale.max(1e-12) * 1e-9;
        }
        Ok(())
    }
    fn project(&self, v: &mut [f64]) -> Result<f64, &'static str> {
        let mut rhs = self.bias;
        for i in 0..3 {
            for j in 0..v.len() {
                rhs[i] += self.jac[i][j] * v[j];
            }
        }
        let mut matrix = self.matrix;
        solve(&mut matrix, &mut rhs, 3)?;
        let mut change = 0f64;
        for j in 0..v.len() {
            let mut dv = 0.;
            for i in 0..3 {
                dv += self.response[i][j] * rhs[i];
            }
            if !dv.is_finite() {
                return Err("invalid pin velocity");
            }
            change = change.max(dv.abs());
            v[j] -= dv;
        }
        Ok(change)
    }
}
#[cfg(not(target_arch = "nvptx64"))]
impl World {
    pub fn with_pins(mut self, pins: Vec<Pin>) -> Result<Self, &'static str> {
        let n = self.model.links.len();
        if pins.len() > MAX_PINS
            || pins.iter().any(|p| {
                p.a >= n
                    || p.b == Some(p.a)
                    || p.b.is_some_and(|i| i >= n)
                    || !p.local_a.iter().chain(&p.local_b).all(|x| x.is_finite())
            })
        {
            return Err("invalid pin endpoints or more than four pins");
        }
        self.pins = pins.into();
        if self
            .pin_errors()
            .iter()
            .any(|e| !e.is_finite() || *e > 1e-6)
        {
            return Err("pin anchors must coincide at home within 1 um");
        }
        Ok(self)
    }
    pub fn pin_errors(&self) -> Vec<f64> {
        if self.pins.is_empty() {
            return vec![];
        }
        let frames = self.link_frames();
        let anchor = |i: usize, a: V| add(frames[i].0, rotate(frames[i].1, a));
        self.pins
            .iter()
            .map(|p| {
                let d = sub(
                    anchor(p.a, p.local_a),
                    p.b.map_or(p.local_b, |i| anchor(i, p.local_b)),
                );
                root64(dot(d, d))
            })
            .collect()
    }
    pub fn with_max_friction(mut self, enabled: bool) -> Self {
        self.max_friction = enabled;
        self
    }
}
