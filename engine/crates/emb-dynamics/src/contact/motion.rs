//! World-axis pose and twist at an arbitrary rigidly attached point.
use super::*;

#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub position: V,
    pub orientation: [f64; 4],
    pub velocity: V,
    pub omega: V,
}
impl Motion {
    pub const WORLD: Self = Self {
        position: [0.; 3],
        orientation: [1., 0., 0., 0.],
        velocity: [0.; 3],
        omega: [0.; 3],
    };
    pub fn axis(&self, i: usize) -> V {
        basis(self.orientation)[i]
    }
    pub fn local(&self, v: V) -> V {
        basis(self.orientation).map(|a| dot(a, v))
    }
    pub fn offset(&self, p: V, q: [f64; 4]) -> Self {
        let d = rotate(basis(self.orientation), p);
        Self {
            position: add(self.position, d),
            orientation: product(self.orientation, q),
            velocity: add(self.velocity, cross(self.omega, d)),
            omega: self.omega,
        }
    }
    pub fn relative_to(&self, r: &Self) -> Self {
        let d = sub(self.position, r.position);
        Self {
            position: r.local(d),
            orientation: product(conjugate(r.orientation), self.orientation),
            velocity: r.local(sub(sub(self.velocity, r.velocity), cross(r.omega, d))),
            omega: r.local(sub(self.omega, r.omega)),
        }
    }
}
impl World {
    /// Indices match the native equality endpoints. Body velocity is
    /// stored at the COM, while each returned twist is at the frame origin.
    pub fn motion_frames(&self) -> Vec<Motion> {
        let n = self.model.links.len();
        let mut f = vec![self.model.root(); n];
        self.model.frames(&self.state, &mut f);
        let mut out: Vec<Motion> = Vec::with_capacity(n + self.bodies.len());
        for (i, l) in self.model.links.iter().enumerate() {
            let p = l.parent.map_or(Motion::WORLD, |k| out[k]);
            let mut v = add(p.velocity, cross(p.omega, sub(f[i].p, p.position)));
            let mut q = product(p.orientation, l.rest);
            if l.slide {
                v = add(v, mul(f[i].axis, self.state.v[i]));
            } else {
                let (s, c) = trig(self.state.q[i] * 0.5);
                let [x, y, z] = mul(l.axis, s);
                q = product(q, [c, x, y, z]);
            }
            out.push(Motion {
                position: f[i].p,
                orientation: q,
                velocity: v,
                omega: f[i].w,
            });
        }
        for b in &self.bodies {
            let x = if let Some(k) = b.link {
                out[k].offset(b.p, b.quat)
            } else {
                Motion {
                    position: b.p,
                    orientation: b.quat,
                    velocity: add(b.v, cross(b.w, sub(b.p, b.center()))),
                    omega: b.w,
                }
            };
            out.push(x);
        }
        out
    }

    pub fn range_sample(&self, origin: V, dir: V, exclude: Option<usize>) -> f64 {
        let n = self.model.links.len();
        let mut result = -1.;
        for (i, shape) in self.shapes().iter().enumerate() {
            let k = self.mounts[i].owner;
            let owner = self.bodies[k].link.unwrap_or(n + k);
            if exclude == Some(owner) {
                continue;
            }
            if let Some(t) = crate::camera::ray_distance(shape, origin, dir) {
                if t >= 0. && (result < 0. || t < result) {
                    result = t
                }
            }
        }
        result
    }
}
