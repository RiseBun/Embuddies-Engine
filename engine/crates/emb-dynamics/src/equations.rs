// Shared by the CPU and standalone no_std NVPTX kernel.
type V = [f64; 3];
type R = [V; 3];
const ID: R = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
fn add(a: V, b: V) -> V {
    core::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: V, b: V) -> V {
    core::array::from_fn(|i| a[i] - b[i])
}
fn mul(a: V, k: f64) -> V {
    a.map(|x| x * k)
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn rotate(r: R, v: V) -> V {
    add(add(mul(r[0], v[0]), mul(r[1], v[1])), mul(r[2], v[2]))
}
fn spin(axis: V, q: f64, v: V) -> V {
    let (s, c) = trig(q);
    add(
        add(mul(v, c), mul(cross(axis, v), s)),
        mul(axis, dot(axis, v) * (1. - c)),
    )
}
#[derive(Clone, Copy, Debug)]
#[cfg_attr(target_arch = "nvptx64", derive(Default))]
pub struct Link {
    pub parent: Option<usize>,
    pub slide: bool,
    pub offset: V,
    pub axis: V,
    pub com: V,
    pub mass: f64,
    pub rest: [f64; 4],
    pub gravcomp: f64,
    pub inertia: R,
    pub armature: f64,
    pub damping: f64,
    pub kp: f64,
    pub home: f64,
    pub kd: f64,
    pub effort: f64,
    pub coupled: Option<usize>,
    pub limits: [f64; 2],
}
#[derive(Clone, Copy)]
struct Frame {
    p: V,
    r: R,
    axis: V,
    w: V,
    alpha: V,
    a: V,
}
impl Frame {
    fn at(&self, d: V) -> V {
        add(
            self.a,
            add(cross(self.alpha, d), cross(self.w, cross(self.w, d))),
        )
    }
}

struct Equations<'a> {
    links: &'a [Link],
    dt: f64,
    gravity: V,
}
impl Equations<'_> {
    fn root(&self) -> Frame {
        Frame {
            p: [0.; 3],
            r: ID,
            axis: [0.; 3],
            w: [0.; 3],
            alpha: [0.; 3],
            a: mul(self.gravity, -1.),
        }
    }
    fn frames(&self, q: &[f64], v: &[f64], f: &mut [Frame]) {
        let root = self.root();
        for (i, l) in self.links.iter().enumerate() {
            let q = q[i];
            let v = v[i];
            let parent = l.parent.map_or(root, |p| f[p]);
            let [w, x, y, z] = l.rest;
            let u = [x, y, z];
            let rest = ID.map(|e| {
                rotate(
                    parent.r,
                    add(e, mul(cross(u, add(cross(u, e), mul(e, w))), 2.)),
                )
            });
            let axis = rotate(rest, l.axis);
            let mut d = rotate(parent.r, l.offset);
            if l.slide {
                d = add(d, mul(axis, q))
            }
            let mut t = Frame {
                axis,
                r: rest,
                p: add(parent.p, d),
                a: parent.at(d),
                ..parent
            };
            let conv = cross(parent.w, mul(axis, v));
            if l.slide {
                t.a = add(t.a, mul(conv, 2.))
            } else {
                t.r = rest.map(|e| spin(axis, q, e));
                t.w = add(t.w, mul(axis, v));
                t.alpha = add(t.alpha, conv);
            }
            f[i] = t;
        }
    }
    fn assemble(&self, q: &[f64], v: &[f64], f: &mut [Frame], m: &mut [f64], b: &mut [f64]) {
        let n = self.links.len();
        m.fill(0.);
        self.frames(q, v, f);
        for (i, l) in self.links.iter().enumerate() {
            let t = f[i];
            let c = rotate(t.r, l.com);
            let center = add(t.p, c);
            let inertia = |x: V| rotate(t.r, rotate(l.inertia, t.r.map(|e| dot(e, x))));
            let force = mul(add(t.at(c), mul(self.gravity, l.gravcomp)), l.mass);
            let torque = add(inertia(t.alpha), cross(t.w, inertia(t.w)));
            m[i * n + i] += l.armature;
            b[i] = 0.;
            // Project each COM wrench and spatial inertia onto ancestor Jacobians.
            let jac = |j: usize| {
                if self.links[j].slide {
                    (f[j].axis, [0.; 3])
                } else {
                    (cross(f[j].axis, sub(center, f[j].p)), f[j].axis)
                }
            };
            let mut row = Some(i);
            while let Some(j) = row {
                let (u, w) = jac(j);
                let iw = inertia(w);
                b[j] -= dot(u, force) + dot(w, torque);
                let mut col = row;
                while let Some(k) = col {
                    let (x, y) = jac(k);
                    m[j * n + k] += l.mass * dot(u, x) + dot(iw, y);
                    col = self.links[k].parent;
                }
                row = self.links[j].parent;
            }
        }
    }

    fn velocity(
        &self,
        q: &[f64],
        v: &mut [f64],
        ctrl: &[f64],
        effort: Option<&[f64]>,
        f: &mut [Frame],
        m: &mut [f64],
        b: &mut [f64],
    ) -> Result<(), &'static str> {
        self.factor(q, v, ctrl, effort, f, m, b)?;
        for i in 0..self.links.len() {
            v[i] += self.dt * b[i];
        }
        Ok(())
    }

    // Re-evaluate the effective inertia after a split drift. Only velocity()
    // applies the actuator and gravity kick, exactly once per outer tick.
    fn factor(
        &self,
        q: &[f64],
        v: &[f64],
        ctrl: &[f64],
        effort: Option<&[f64]>,
        f: &mut [Frame],
        m: &mut [f64],
        b: &mut [f64],
    ) -> Result<(), &'static str> {
        let n = self.links.len();
        let h = self.dt;
        self.assemble(q, v, f, m, b);
        for (i, l) in self.links.iter().enumerate() {
            let v = v[i];
            let target = bound(ctrl[l.coupled.unwrap_or(i)], l.limits[0], l.limits[1]);
            let drive = l.kp * (target - q[i]) - l.kd * v + effort.map_or(0., |u| u[i]);
            b[i] += bound(drive, -l.effort, l.effort) - l.damping * v;
            m[i * n + i] += h * (l.damping + if drive.abs() < l.effort { l.kd } else { 0. });
        }
        // Eliminate unit-ratio mimic coordinates using P^T M P and P^T b.
        // Keep a dummy diagonal for followers so the factor remains full size.
        for (i, l) in self.links.iter().enumerate() {
            if let Some(j) = l.coupled {
                b[j] += b[i];
                b[i] = 0.;
                m[j * n + j] += m[i * n + i] + 2. * m[i * n + j];
                for k in 0..n {
                    if k == i {
                        continue;
                    }
                    let src = i.max(k) * n + i.min(k);
                    if k != j {
                        m[j.max(k) * n + j.min(k)] += m[src];
                    }
                    m[src] = 0.;
                }
                m[i * n + i] = 1.;
            }
        }
        solve(m, b, n)
    }
    fn position(&self, q: &mut [f64], v: &mut [f64]) -> Result<(), &'static str> {
        let h = self.dt;
        for (i, l) in self.links.iter().enumerate() {
            if let Some(j) = l.coupled {
                v[i] = v[j];
                q[i] = q[j];
            }
        }
        for (i, l) in self.links.iter().enumerate() {
            q[i] += h * v[i];
            if !v[i].is_finite() || !q[i].is_finite() {
                return Err("unstable integration");
            }
            let clipped = bound(q[i], l.limits[0], l.limits[1]);
            if clipped != q[i] {
                q[i] = clipped;
                v[i] = 0.;
            }
        }

        Ok(())
    }
}
// Cholesky solve in place using only the lower triangle.
fn solve(m: &mut [f64], b: &mut [f64], n: usize) -> Result<(), &'static str> {
    for i in 0..n {
        for j in 0..=i {
            let mut x = m[i * n + j];
            for k in 0..j {
                x -= m[i * n + k] * m[j * n + k]
            }
            m[i * n + j] = if i == j {
                if x <= 0. || !x.is_finite() {
                    return Err("singular mass matrix");
                }
                root64(x)
            } else {
                x / m[j * n + j]
            };
        }
        for j in 0..i {
            b[i] -= m[i * n + j] * b[j]
        }
        b[i] /= m[i * n + i];
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            b[i] -= m[j * n + i] * b[j]
        }
        b[i] /= m[i * n + i];
    }
    Ok(())
}

// Model validation guarantees ordered finite limits. Avoid formatting panic
// paths on the device, while propagating non-finite values to state checks.
fn bound(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}
