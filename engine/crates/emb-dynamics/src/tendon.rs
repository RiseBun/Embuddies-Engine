include!("wrap.rs");
// Rust implementation of MuJoCo 3.3.1 mj_tendon and the tendon-level
// spring-damper terms in engine_passive.c. See THIRD_PARTY.md.
// All records contain only binary64 words. A length prefix lets CUDA
// iterate the same immutable buffer without allocation or host pointers.
#[cfg(not(target_arch = "nvptx64"))]
#[derive(Clone, Debug)]
pub struct Attachment {
    pub link: Option<usize>,
    pub pos: V,
}
#[cfg(not(target_arch = "nvptx64"))]
#[derive(Clone, Debug)]
pub struct Guide {
    pub cylinder: bool,
    pub radius: f64,
    pub frame: Attachment,
    pub basis: [V; 2],
    pub side: Option<Attachment>,
}
#[cfg(not(target_arch = "nvptx64"))]
#[derive(Clone, Debug)]
pub enum TendonPath {
    Routed(Vec<(Attachment, Attachment, f64, Option<Guide>)>),
    Fixed(Vec<f64>),
    Spatial(Vec<(Attachment, Attachment, f64)>),
}
#[cfg(not(target_arch = "nvptx64"))]
pub struct Tendon {
    pub path: TendonPath,
    pub stiffness: f64,
    pub damping: f64,
    pub rest: Option<[f64; 2]>,
    pub armature: f64,
    /// Control slot, gain, position and velocity feedback, force cap.
    pub drive: Option<(usize, [f64; 4])>,
}
#[derive(Clone, Copy)]
struct Cables<'a>(&'a [f64]);
const HEADER: usize = 12;
impl<'a> Iterator for Cables<'a> {
    type Item = &'a [f64];
    fn next(&mut self) -> Option<Self::Item> {
        let n = *self.0.first()? as usize;
        let (row, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(row)
    }
}
struct CableEval {
    j: [f64; TREE_CAP],
    length: f64,
    rate: f64,
}
impl CableEval {
    fn point(a: &[f64], f: &[Frame]) -> V {
        let p = [a[1], a[2], a[3]];
        if a[0] < 0. {
            p
        } else {
            let t = f[a[0] as usize];
            add(t.p, rotate(t.r, p))
        }
    }
    fn measure(row: &[f64], q: &[f64], v: &[f64], links: &[Link], f: &[Frame]) -> Self {
        let mut j = [0.; TREE_CAP];
        let mut length = 0.;
        if row[6] == 0. {
            for i in 0..q.len() {
                j[i] = row[HEADER + i];
                length += j[i] * q[i];
            }
        } else {
            for seg in row[HEADER..].chunks_exact(wrapping::stride(row[6])) {
                let a = Self::point(seg, f);
                let b = Self::point(&seg[4..], f);
                let mut straight = |ia: f64, a: V, ib: f64, b: V| {
                    let d = sub(b, a);
                    let len = root64(dot(d, d));
                    length += len / seg[8];
                    if len < 1e-15 || ia == ib {
                        return;
                    }
                    let dir = mul(d, 1. / (len * seg[8]));
                    for (id, x, sign) in [(ia, a, -1.), (ib, b, 1.)] {
                        if id < 0. {
                            continue;
                        }
                        let mut idx = Some(id as usize);
                        while let Some(k) = idx {
                            let t = f[k];
                            let axis = if links[k].slide {
                                t.axis
                            } else {
                                cross(t.axis, sub(x, t.p))
                            };
                            j[k] += sign * dot(dir, axis);
                            idx = links[k].parent;
                        }
                    }
                };
                if let Some(arc) = wrapping::route(seg, f, a, b) {
                    straight(seg[0], a, seg[11], arc.start);
                    straight(seg[11], arc.end, seg[4], b);
                    length += arc.length / seg[8];
                } else {
                    straight(seg[0], a, seg[4], b);
                }
            }
        }
        let rate = j.iter().zip(v).map(|(k, x)| k * x).sum();
        Self { j, length, rate }
    }
    // Jdot*v is the acceleration of cable length at zero joint
    // acceleration. Account for both endpoint acceleration and the
    // change of the segment unit direction along the trajectory.
    fn curvature(row: &[f64], v: &[f64], links: &[Link], f: &[Frame], gravity: V) -> f64 {
        if row[6] == 0. {
            return 0.;
        }
        let endpoint = |a: &[f64]| {
            let x = Self::point(a, f);
            if a[0] < 0. {
                return (x, [0.; 3], [0.; 3]);
            }
            let id = a[0] as usize;
            let mut i = Some(id);
            let mut vel = [0.; 3];
            while let Some(k) = i {
                let axis = if links[k].slide {
                    f[k].axis
                } else {
                    cross(f[k].axis, sub(x, f[k].p))
                };
                vel = add(vel, mul(axis, v[k]));
                i = links[k].parent;
            }
            (x, vel, add(f[id].at(sub(x, f[id].p)), gravity))
        };
        let mut acc = 0.;
        for seg in row[HEADER..].chunks_exact(9) {
            let (x, vx, ax) = endpoint(seg);
            let (y, vy, ay) = endpoint(&seg[4..]);
            let d = sub(y, x);
            let l = root64(dot(d, d));
            if l < 1e-15 {
                continue;
            }
            let unit = mul(d, 1. / l);
            let speed = sub(vy, vx);
            let transverse = sub(speed, mul(unit, dot(speed, unit)));
            acc += (dot(unit, sub(ay, ax)) + dot(transverse, transverse) / l) / seg[8];
        }
        acc
    }
    fn load(&self, row: &[f64], u: &[f64]) -> (f64, f64) {
        let spring = row[1] * (bound(self.length, row[3], row[4]) - self.length);
        let mut force = spring - row[2] * self.rate;
        let mut damping = row[2];
        if row[7] >= 0. {
            let drive = row[8] * u[row[7] as usize] - row[9] * self.length - row[10] * self.rate;
            force += bound(drive, -row[11], row[11]);
            if drive.abs() < row[11] {
                damping += row[10];
            }
        }
        (force, damping)
    }
}
impl Equations<'_> {
    fn outer(&self, m: &mut [f64], j: &[f64], scale: f64) {
        if scale == 0. {
            return;
        }
        for i in 0..self.links.len() {
            if j[i] == 0. {
                continue;
            }
            for k in 0..=i {
                // mj_tendonArmature stores the outer product only at
                // entries of the tree mass pattern. Tendon forces, in
                // contrast, always act on all contributing branches.
                if j[k] != 0. && self.pattern.has(i, k) {
                    m[self.pattern.index(i, k)] += scale * j[i] * j[k];
                }
            }
        }
    }
    fn cable_force(
        &self,
        q: &[f64],
        v: &[f64],
        u: &[f64],
        f: &[Frame],
        m: &mut [f64],
        b: &mut [f64],
    ) {
        for row in Cables(self.tendons) {
            let x = CableEval::measure(row, q, v, self.links, f);
            let (force, damp) = x.load(row, u);
            for i in 0..q.len() {
                b[i] += x.j[i] * force;
            }
            if self.integrator == Integrator::ImplicitFast {
                self.outer(m, &x.j, self.dt * damp);
            }
        }
    }
}
#[cfg(not(target_arch = "nvptx64"))]
impl Model {
    pub fn with_tendons(mut self, paths: Vec<Tendon>) -> Result<Self, &'static str> {
        if paths.len() > 256 {
            return Err("at most 256 tendons");
        }
        let n = self.links.len();
        let home = self.zero();
        let mut f = vec![self.root(); n];
        self.frames(&home, &mut f);
        let mut data = Vec::new();
        for path in paths {
            let start = data.len();
            if ![path.stiffness, path.damping, path.armature]
                .iter()
                .all(|k| k.is_finite() && *k >= 0.)
            {
                return Err("invalid tendon parameters");
            }
            data.extend([
                0.,
                path.stiffness,
                path.damping,
                0.,
                0.,
                path.armature,
                0.,
                -1.,
                0.,
                0.,
                0.,
                0.,
            ]);
            if let Some((k, p)) = path.drive {
                if k >= n
                    || !p.iter().all(|x| x.is_finite())
                    || p[1] < 0.
                    || p[2] < 0.
                    || p[3] <= 0.
                {
                    return Err("invalid tendon actuator");
                }
                data[start + 7] = k as f64;
                data[start + 8..start + HEADER].copy_from_slice(&p);
            }
            match path.path {
                TendonPath::Fixed(c) => {
                    if c.len() != n
                        || !c.iter().all(|x| x.is_finite())
                        || !c.iter().any(|x| *x != 0.)
                    {
                        return Err("invalid tendon coefficients");
                    }
                    data.extend(c);
                }
                spatial => {
                    let (segments, routed) = match spatial {
                        TendonPath::Spatial(v) => (
                            v.into_iter().map(|(a, b, d)| (a, b, d, None)).collect(),
                            false,
                        ),
                        TendonPath::Routed(v) => (v, true),
                        _ => unreachable!(),
                    };
                    if routed && path.armature != 0. {
                        return Err("wrapped tendon armature needs path curvature");
                    }
                    if segments.is_empty() || segments.len() > 256 {
                        return Err("invalid tendon segment count");
                    }
                    data[start + 6] = if routed { 2. } else { 1. };
                    for (a, b, d, guide) in segments {
                        for at in [a, b] {
                            if at.link.is_some_and(|i| i >= n)
                                || !at.pos.iter().all(|x| x.is_finite())
                            {
                                return Err("invalid tendon site");
                            }
                            data.push(at.link.map_or(-1., |i| i as f64));
                            data.extend(at.pos);
                        }
                        if !(d.is_finite() && d > 0.) {
                            return Err("invalid pulley divisor");
                        }
                        data.push(d);
                        if routed {
                            let Some(g) = guide else {
                                data.extend([0.; wrapping::STRIDE - 9]);
                                continue;
                            };
                            let [x, y] = g.basis;
                            if !g.radius.is_finite()
                                || g.radius < 1e-15
                                || !((dot(x, x) - 1.).abs() < 1e-10
                                    && (dot(y, y) - 1.).abs() < 1e-10
                                    && dot(x, y).abs() < 1e-10)
                            {
                                return Err("invalid tendon guide frame or radius");
                            }
                            data.extend([if g.cylinder { 2. } else { 1. }, g.radius]);
                            for at in [Some(&g.frame), g.side.as_ref()].into_iter().flatten() {
                                if at.link.is_some_and(|k| k >= n)
                                    || !at.pos.iter().all(|z| z.is_finite())
                                {
                                    return Err("invalid guide mount");
                                }
                            }
                            data.push(g.frame.link.map_or(-1., |k| k as f64));
                            data.extend(g.frame.pos);
                            data.extend(x);
                            data.extend(y);
                            if let Some(at) = g.side {
                                data.push(at.link.map_or(-1., |k| k as f64));
                                data.extend(at.pos);
                            } else {
                                data.extend([-2., 0., 0., 0.]);
                            }
                        }
                    }
                }
            }
            let l = CableEval::measure(&data[start..], &home.q, &home.v, &self.links, &f).length;
            let [lo, hi] = path.rest.unwrap_or([l, l]);
            if !l.is_finite() || !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err("invalid spring length");
            }
            data[start + 3] = lo;
            data[start + 4] = hi;
            data[start] = (data.len() - start) as f64;
        }
        self.tendons = data.into();
        Ok(self)
    }
}
#[cfg(not(target_arch = "nvptx64"))]
impl contact::World {
    pub fn cable_segments(&self) -> Vec<[V; 2]> {
        if self.model.tendons.is_empty() {
            return vec![];
        }
        let mut f = vec![self.model.root(); self.model.links.len()];
        self.model.frames(&self.state, &mut f);
        let mut out = vec![];
        for row in Cables(&self.model.tendons) {
            if row[6] != 0. {
                for s in row[HEADER..].chunks_exact(wrapping::stride(row[6])) {
                    let a = CableEval::point(s, &f);
                    let b = CableEval::point(&s[4..], &f);
                    if let Some(t) = wrapping::route(s, &f, a, b) {
                        out.push([a, t.start]);
                        let n = (t.sweep.abs() * 32.).ceil() as usize;
                        let mut last = t.start;
                        for i in 1..=n {
                            let h = i as f64 / n as f64;
                            let next = if i == n {
                                t.end
                            } else {
                                add(
                                    add(t.origin, mul(t.axis, h * t.rise)),
                                    spin(t.axis, h * t.sweep, sub(t.start, t.origin)),
                                )
                            };
                            out.push([last, next]);
                            last = next;
                        }
                        out.push([t.end, b]);
                    } else {
                        out.push([a, b]);
                    }
                }
            }
        }
        out
    }
    pub fn tendon_state(&self) -> Vec<(f64, f64)> {
        let mut f = vec![self.model.root(); self.model.links.len()];
        self.model.frames(&self.state, &mut f);
        Cables(&self.model.tendons)
            .map(|row| {
                let x =
                    CableEval::measure(row, &self.state.q, &self.state.v, &self.model.links, &f);
                (x.length, x.rate)
            })
            .collect()
    }
}
