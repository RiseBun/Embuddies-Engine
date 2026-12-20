// A bilateral block has up to three scalar rows. Index [0,n) refers to
// articulated links, n+owner to a dynamic rigid body, and None to the world.
include!("compliance.rs");
const MAX_PINS: usize = 8;
#[derive(Clone, Copy, Default, Debug)]
pub struct Pin {
    pub a: usize,
    pub b: Option<usize>,
    pub local_a: V,
    pub local_b: V,
}
#[derive(Clone, Copy, Default, Debug)]
pub enum Law {
    #[default]
    Point,
    Rotation(Q, f64),
    Joint([f64; 5]),
}
#[derive(Clone, Copy, Default, Debug)]
pub struct Equality {
    pub soft: Option<Compliance>,
    pub pin: Pin,
    pub law: Law,
}

fn pose(id: Option<usize>, m: &Equations, q: &[f64], f: &[Frame], bodies: &[Body]) -> (V, Q) {
    let Some(id) = id else {
        return ([0.; 3], [1., 0., 0., 0.]);
    };
    if id >= q.len() {
        let b = &bodies[id - q.len()];
        return (b.p, b.quat);
    }
    let mut i = Some(id);
    let mut rot = [1., 0., 0., 0.];
    while let Some(k) = i {
        let j = &m.links[k];
        if !j.slide {
            let (s, c) = trig(0.5 * q[k]);
            let [x, y, z] = mul(j.axis, s);
            rot = product([c, x, y, z], rot);
        }
        rot = product(j.rest, rot);
        i = j.parent;
    }
    (f[id].p, rot)
}
fn point(pose: (V, Q), offset: V) -> V {
    add(pose.0, rotate(basis(pose.1), offset))
}
fn residual(e: &Equality, m: &Equations, q: &[f64], f: &[Frame], bodies: &[Body]) -> V {
    let p = e.pin;
    if let Law::Joint(c) = e.law {
        let x = p.b.map_or(0., |j| q[j] - m.links[j].home);
        return [q[p.a] - m.links[p.a].home - polynomial(x, c).0, 0., 0.];
    }
    let a = pose(Some(p.a), m, q, f, bodies);
    let b = pose(p.b, m, q, f, bodies);
    match e.law {
        Law::Rotation(rel, scale) => mul(weld_axes(a.1, b.1, rel).0, scale),
        _ => sub(point(a, p.local_a), point(b, p.local_b)),
    }
}
#[derive(Clone, Copy)]
struct RigidRows {
    body: Option<usize>,
    linear: R,
    angular: R,
    dv: R,
    dw: R,
}
impl RigidRows {
    const EMPTY: Self = Self {
        body: None,
        linear: [[0.; 3]; 3],
        angular: [[0.; 3]; 3],
        dv: [[0.; 3]; 3],
        dw: [[0.; 3]; 3],
    };
}
#[derive(Clone, Copy)]
struct Block {
    jac: [[f64; STOP_CAPACITY]; 3],
    response: [[f64; STOP_CAPACITY]; 3],
    rigid: [RigidRows; 2],
    matrix: [f64; 9],
    bias: V,
    regularizer: f64,
}
impl Block {
    const EMPTY: Self = Self {
        jac: [[0.; STOP_CAPACITY]; 3],
        response: [[0.; STOP_CAPACITY]; 3],
        rigid: [RigidRows::EMPTY; 2],
        matrix: [0.; 9],
        bias: [0.; 3],
        regularizer: 0.,
    };
    fn prepare(
        &mut self,
        e: &Equality,
        m: &Equations,
        q: &[f64],
        f: &[Frame],
        l: &[f64],
        bodies: &[Body],
    ) -> Result<(), &'static str> {
        let p = e.pin;
        let n = q.len();
        self.bias = mul(residual(e, m, q, f, bodies), 0.2 / m.dt);
        if let Law::Joint(c) = e.law {
            self.jac[0][p.a] = 1.;
            if let Some(k) = p.b {
                self.jac[0][k] = -polynomial(q[k] - m.links[k].home, c).1;
            }
        } else {
            let axes = if let Law::Rotation(rel, scale) = e.law {
                Some(
                    weld_axes(
                        pose(Some(p.a), m, q, f, bodies).1,
                        pose(p.b, m, q, f, bodies).1,
                        rel,
                    )
                    .1
                    .map(|a| mul(a, scale)),
                )
            } else {
                None
            };
            for (side, (mut id, offset, sign)) in
                [(Some(p.a), p.local_a, 1.), (p.b, p.local_b, -1.)]
                    .into_iter()
                    .enumerate()
            {
                let x = point(pose(id, m, q, f, bodies), offset);
                if let Some(k) = id.filter(|&k| k >= n) {
                    let b = &bodies[k - n];
                    let r = &mut self.rigid[side];
                    r.body = Some(k - n);
                    for i in 0..3 {
                        if let Some(rot) = axes {
                            r.angular[i] = mul(rot[i], sign);
                        } else {
                            r.linear[i] = mul(ID[i], sign);
                            r.angular[i] = cross(sub(x, b.center()), r.linear[i]);
                        }
                        r.dv[i] = mul(r.linear[i], 1. / b.mass);
                        r.dw[i] = b.inv(r.angular[i]);
                    }
                    for i in 0..3 {
                        for j in 0..3 {
                            self.matrix[3 * i + j] +=
                                dot(r.linear[i], r.dv[j]) + dot(r.angular[i], r.dw[j]);
                        }
                    }
                    continue;
                }
                while let Some(i) = id {
                    let j = &m.links[i];
                    let axis = if let Some(rot) = axes {
                        if j.slide {
                            [0.; 3]
                        } else {
                            rot.map(|r| dot(r, f[i].axis))
                        }
                    } else if j.slide {
                        f[i].axis
                    } else {
                        cross(f[i].axis, sub(x, f[i].p))
                    };
                    for k in 0..3 {
                        self.jac[k][j.coupled.unwrap_or(i)] += sign * axis[k];
                    }
                    id = j.parent;
                }
            }
        }
        for k in 0..3 {
            let mut rhs = vec![0.; n];
            for j in 0..n {
                rhs[j] = self.jac[k][j];
            }
            let r = backsolve(m, l, rhs);
            for j in 0..n {
                self.response[k][j] = r[j];
            }
            for i in 0..3 {
                for j in 0..n {
                    self.matrix[3 * i + k] += self.jac[i][j] * r[j];
                }
            }
        }
        if e.soft.is_some() {
            return Ok(());
        }
        let scale = self.matrix[0].max(self.matrix[4]).max(self.matrix[8]);
        if !scale.is_finite() {
            return Err("invalid equality inertia");
        }
        for i in 0..3 {
            self.matrix[i * 4] += scale.max(1e-12) * 1e-9;
        }
        Ok(())
    }
}
// Assemble J M^-1 J^T for all bilateral rows, including angular/linear
// coupling through shared free bodies. Factor once per impact interval.
const DIM: usize = MAX_PINS * 3;
struct Schur([f64; DIM * DIM]);
impl Schur {
    fn factor(&mut self, blocks: &[Block], n: usize) -> Result<(), &'static str> {
        let size = blocks.len() * 3;
        for i in 0..size {
            let a = &blocks[i / 3];
            let u = i % 3;
            for j in 0..=i {
                let b = &blocks[j / 3];
                let v = j % 3;
                if i / 3 == j / 3 {
                    self.0[i * size + j] = a.matrix[u * 3 + v];
                    continue;
                }
                let mut x = 0.;
                for k in 0..n {
                    x += a.jac[u][k] * b.response[v][k];
                }
                for r in &a.rigid {
                    if r.body.is_none() {
                        continue;
                    }
                    for s in &b.rigid {
                        if s.body == r.body {
                            x += dot(r.linear[u], s.dv[v]) + dot(r.angular[u], s.dw[v]);
                        }
                    }
                }
                self.0[i * size + j] = x;
            }
        }
        if size > 0 {
            crate::factor_ld(&mut self.0, size)?;
        }
        Ok(())
    }
    fn project(
        &self,
        blocks: &[Block],
        v: &mut [f64],
        bodies: &mut [Body],
        impulse: &mut [f64; DIM],
    ) -> Result<f64, &'static str> {
        let size = blocks.len() * 3;
        let mut rhs = [0.; DIM];
        for i in 0..size {
            let b = &blocks[i / 3];
            let row = i % 3;
            let mut z = b.bias[row];
            for k in 0..v.len() {
                z += b.jac[row][k] * v[k];
            }
            for r in &b.rigid {
                if let Some(k) = r.body {
                    z += dot(r.linear[row], bodies[k].v) + dot(r.angular[row], bodies[k].w);
                }
            }
            rhs[i] = z - b.regularizer * impulse[i];
        }
        crate::ld_solve(&self.0, &mut rhs, size);
        for i in 0..size {
            impulse[i] += rhs[i];
        }
        let mut change = 0f64;
        for j in 0..v.len() {
            let mut dv = 0.;
            for i in 0..size {
                dv += blocks[i / 3].response[i % 3][j] * rhs[i];
            }
            if !dv.is_finite() {
                return Err("invalid equality velocity");
            }
            change = change.max(dv.abs());
            v[j] -= dv;
        }
        // Sum before applying so cancelling reactions do not appear as drift.
        for (i, b) in blocks.iter().enumerate() {
            for r in &b.rigid {
                let Some(k) = r.body else { continue };
                if blocks[..i]
                    .iter()
                    .any(|p| p.rigid.iter().any(|s| s.body == Some(k)))
                {
                    continue;
                }
                let mut dv = [0.; 3];
                let mut dw = [0.; 3];
                for j in i..blocks.len() {
                    for s in &blocks[j].rigid {
                        if s.body == Some(k) {
                            let x = [rhs[3 * j], rhs[3 * j + 1], rhs[3 * j + 2]];
                            dv = add(dv, rotate(s.dv, x));
                            dw = add(dw, rotate(s.dw, x));
                        }
                    }
                }
                if !dv.iter().chain(&dw).all(|v| v.is_finite()) {
                    return Err("invalid rigid constraint impulse");
                }
                for i in 0..3 {
                    change = change.max(dv[i].abs()).max(dw[i].abs());
                }
                bodies[k].v = sub(bodies[k].v, dv);
                bodies[k].w = sub(bodies[k].w, dw);
            }
        }
        Ok(change)
    }
}
#[cfg(not(target_arch = "nvptx64"))]
impl World {
    /// Express an anchor on A in B's current frame (None means world).
    pub fn matching_anchor(&self, a: usize, local: V, b: Option<usize>) -> Result<V, &'static str> {
        let n = self.model.links.len();
        let limit = n + self.bodies.len();
        if a >= limit || b.is_some_and(|k| k >= limit) {
            return Err("invalid anchor endpoint");
        }
        let mut frames = vec![self.model.root(); n];
        self.model.frames(&self.state, &mut frames);
        let get = |id| {
            pose(
                id,
                &self.model.equations(),
                &self.state.q,
                &frames,
                &self.bodies,
            )
        };
        let (origin, rot) = get(b);
        let delta = sub(point(get(Some(a)), local), origin);
        Ok(basis(rot).map(|axis| dot(axis, delta)))
    }
    pub fn with_pins(self, pins: Vec<Pin>) -> Result<Self, &'static str> {
        self.with_equalities(
            pins.into_iter()
                .map(|pin| Equality {
                    pin,
                    soft: None,
                    law: Law::Point,
                })
                .collect(),
        )
    }
    pub fn with_equalities(mut self, mut eq: Vec<Equality>) -> Result<Self, &'static str> {
        let n = self.model.links.len();
        let valid = |k: usize| k < n || self.bodies.get(k - n).is_some_and(|b| b.mass > 0.);
        if eq.len() > MAX_PINS {
            return Err("maximum of 8 equality blocks exceeded");
        }
        let mut f = vec![self.model.root(); n];
        self.model.frames(&self.state, &mut f);
        for e in &mut eq {
            let p = e.pin;
            if !valid(p.a)
                || p.b == Some(p.a)
                || p.b.is_some_and(|k| !valid(k))
                || !p.local_a.iter().chain(&p.local_b).all(|x| x.is_finite())
            {
                return Err("invalid equality endpoints");
            }
            match &mut e.law {
                Law::Joint(c) => {
                    if [Some(p.a), p.b]
                        .into_iter()
                        .flatten()
                        .any(|i| i >= n || self.model.links[i].coupled.is_some())
                        || !c.iter().all(|x| x.is_finite())
                    {
                        return Err("invalid joint polynomial");
                    }
                }
                Law::Rotation(rel, scale) => {
                    if !scale.is_finite() || *scale < 0. {
                        return Err("invalid weld torquescale");
                    }
                    let rot =
                        |id| pose(id, &self.model.equations(), &self.state.q, &f, &self.bodies).1;
                    *rel = product(conjugate(rot(Some(p.a))), rot(p.b));
                }
                Law::Point => {}
            }
        }
        if eq.iter().any(|e| e.soft.is_some()) {
            let op = self.model.mass_operator(&self.state.q)?;
            for e in &mut eq {
                if let Some(s) = &mut e.soft {
                    *s = Compliance::new(s.solref, s.solimp)?;
                    for id in [Some(e.pin.a), e.pin.b].into_iter().flatten() {
                        s.weight += home_weight(&self, &f, &op, id, e.law)?;
                    }
                }
            }
        }
        self.pins = eq.into();
        if self
            .equality_residuals()
            .iter()
            .zip(self.pins.iter())
            .any(|(v, e)| {
                let len = root64(dot(*v, *v));
                !len.is_finite() || (e.soft.is_none() && matches!(e.law, Law::Point) && len > 1e-6)
            })
        {
            return Err("anchors must coincide at home within 1 um");
        }
        Ok(self)
    }
    pub fn equality_residuals(&self) -> Vec<V> {
        if self.pins.is_empty() {
            return vec![];
        }
        let mut f = vec![self.model.root(); self.model.links.len()];
        self.model.frames(&self.state, &mut f);
        self.pins
            .iter()
            .map(|e| residual(e, &self.model.equations(), &self.state.q, &f, &self.bodies))
            .collect()
    }
    pub fn pin_errors(&self) -> Vec<f64> {
        self.equality_residuals()
            .into_iter()
            .zip(self.pins.iter())
            .filter(|(_, e)| matches!(e.law, Law::Point))
            .map(|(v, _)| root64(dot(v, v)))
            .collect()
    }
    pub fn with_max_friction(mut self, enabled: bool) -> Self {
        self.max_friction = enabled;
        self
    }
    pub fn with_impedance_ratio(mut self, r: f64) -> Result<Self, &'static str> {
        if !r.is_finite() || r <= 0. || r > 1e6 {
            return Err("invalid friction impedance ratio");
        }
        self.impratio = r;
        Ok(self)
    }
}
