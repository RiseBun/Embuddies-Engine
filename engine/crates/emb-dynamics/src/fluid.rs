// Modified Rust port of mj_inertiaBoxFluidModel and mjd_inertiaBoxFluid.
// Copyright 2021 DeepMind Technologies Limited, Apache-2.0. See THIRD_PARTY.md.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fluid {
    pub density: f64,
    pub viscosity: f64,
    pub wind: V,
}
#[cfg(not(target_arch = "nvptx64"))]
impl Model {
    /// Negative owners encode free collider indices as -1-index. Other
    /// owners refer to articulated links. Sections are in the parent frame.
    pub fn with_fluid_sections(
        mut self,
        sections: Vec<(f64, f64, V, R)>,
    ) -> Result<Self, &'static str> {
        if sections.len() > 4096 {
            return Err("too many fluid sections");
        }
        let mut words = Vec::new();
        for (id, m, c, t) in sections {
            if id.fract() != 0.
                || id >= self.links.len() as f64
                || id < -512.
                || !(m > 0.)
                || !(0..3).all(|i| t[i][i] > 0.)
            {
                return Err("invalid fluid section");
            }
            words.extend([id, m]);
            words.extend(c);
            words.extend(t.into_iter().flatten());
        }
        if !words.iter().all(|x| x.is_finite()) {
            return Err("nonfinite fluid section");
        }
        self.sections = words.into();
        Ok(self)
    }
    pub fn with_fluid(mut self, fluid: Fluid) -> Result<Self, &'static str> {
        if !fluid.wind.iter().all(|x| x.is_finite())
            || ![fluid.density, fluid.viscosity]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.)
        {
            return Err("invalid fluid density, viscosity or wind");
        }
        self.fluid = fluid;
        Ok(self)
    }
}

struct DragBox {
    axes: R,
    side: V,
    linear: f64,
    angular: f64,
    rho: f64,
}
impl Fluid {
    fn enabled(self) -> bool {
        self.density > 0. || self.viscosity > 0.
    }
    fn drag(self, mass: f64, mut tensor: R, mut axes: R) -> DragBox {
        // Diagonalize the local COM tensor by orthogonal Jacobi rotations.
        // Keep each dimension paired with its principal axis, including
        // unsorted diagonal tensors, without forming a world-frame tensor.
        for _ in 0..16 {
            let mut i = 0;
            let mut j = 1;
            for k in 0..2 {
                if tensor[k][2].abs() > tensor[i][j].abs() {
                    i = k;
                    j = 2;
                }
            }
            let a = tensor[i][i];
            let b = tensor[j][j];
            let off = tensor[i][j];
            if off.abs() <= 1e-15 * (a.abs() + b.abs()) {
                break;
            }
            let tau = (b - a) / (2. * off);
            let t = 1.0_f64.copysign(tau) / (tau.abs() + root64(1. + tau * tau));
            let c = 1. / root64(1. + t * t);
            let s = c * t;
            let k = 3 - i - j;
            let (x, y) = (tensor[i][k], tensor[j][k]);
            tensor[i][k] = c * x - s * y;
            tensor[k][i] = tensor[i][k];
            tensor[j][k] = s * x + c * y;
            tensor[k][j] = tensor[j][k];
            tensor[i][i] = a - t * off;
            tensor[j][j] = b + t * off;
            tensor[i][j] = 0.;
            tensor[j][i] = 0.;
            let (u, v) = (axes[i], axes[j]);
            axes[i] = sub(mul(u, c), mul(v, s));
            axes[j] = add(mul(u, s), mul(v, c));
        }
        let side: V = core::array::from_fn(|i| {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            root64((tensor[j][j] + tensor[k][k] - tensor[i][i]).max(1e-15) / mass * 6.)
        });
        let d = (side[0] + side[1] + side[2]) / 3.;
        let nu = core::f64::consts::PI * self.viscosity;
        DragBox {
            axes,
            side,
            linear: 3. * nu * d,
            angular: nu * d * d * d,
            rho: self.density,
        }
    }
}
impl DragBox {
    // Return signed force and positive resistance (-d force / d speed).
    fn component(&self, i: usize, spin: bool, speed: f64) -> (f64, f64) {
        let a = self.side[(i + 1) % 3];
        let b = self.side[(i + 2) % 3];
        let (visc, quad) = if spin {
            (
                self.angular,
                self.rho * self.side[i] * (a * a * a * a + b * b * b * b) / 64.,
            )
        } else {
            (self.linear, 0.5 * self.rho * a * b)
        };
        let flow = quad * speed.abs();
        (-(visc + flow) * speed, visc + 2. * flow)
    }
    fn apply(&self, spin: bool, v: V) -> V {
        let mut force = [0.; 3];
        for i in 0..3 {
            let axis = self.axes[i];
            force = add(force, mul(axis, self.component(i, spin, dot(axis, v)).0));
        }
        force
    }
    fn resistance(&self, spin: bool, v: V, delta: V) -> V {
        let mut result = [0.; 3];
        for i in 0..3 {
            let axis = self.axes[i];
            result = add(
                result,
                mul(
                    axis,
                    self.component(i, spin, dot(axis, v)).1 * dot(axis, delta),
                ),
            );
        }
        result
    }
}
impl Equations<'_> {
    fn sections_for(&self, id: f64) -> impl Iterator<Item = (f64, V, R)> + '_ {
        self.sections
            .chunks_exact(14)
            .filter(move |s| s[0] == id)
            .map(|s| {
                (
                    s[1],
                    [s[2], s[3], s[4]],
                    core::array::from_fn(|i| core::array::from_fn(|j| s[5 + 3 * i + j])),
                )
            })
    }
    // Construct one principal component of the body COM Jacobian at a time.
    // Callers accumulate J^T f and J^T D J in their native matrix layout.
    fn drag_rows(
        &self,
        v: &[f64],
        frames: &[Frame],
        mut emit: impl FnMut(usize, &[f64], f64, f64),
    ) {
        if !self.fluid.enabled() {
            return;
        }
        for (i, l) in self.links.iter().enumerate() {
            if l.mass < 1e-15 {
                continue;
            }
            let f = frames[i];
            let mut sections = self.sections_for(i as f64).peekable();
            let fallback = sections
                .peek()
                .is_none()
                .then_some((l.mass, l.com, l.inertia));
            for (mass, com, tensor) in sections.chain(fallback) {
                let drag = self.fluid.drag(mass, tensor, f.r);
                let center = add(f.p, rotate(f.r, com));
                for k in 0..6 {
                    let spin = k >= 3;
                    let axis = drag.axes[k % 3];
                    let mut j = [0.; TREE_CAP];
                    let mut speed = if spin {
                        0.
                    } else {
                        -dot(self.fluid.wind, axis)
                    };
                    let mut link = Some(i);
                    while let Some(a) = link {
                        let g = frames[a];
                        j[a] = if self.links[a].slide {
                            if spin {
                                0.
                            } else {
                                dot(axis, g.axis)
                            }
                        } else if spin {
                            dot(axis, g.axis)
                        } else {
                            dot(axis, cross(g.axis, sub(center, g.p)))
                        };
                        speed += j[a] * v[a];
                        link = self.links[a].parent;
                    }
                    let (force, damp) = drag.component(k % 3, spin, speed);
                    emit(i, &j[..v.len()], force, damp);
                }
            }
        }
    }
}
