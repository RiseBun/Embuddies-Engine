// Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Modified Rust port of MuJoCo 3.3.1 engine_core_smooth.c and engine_forward.c.
// Dense storage and owned arrays; indices follow the compiled model.
use crate::support::{normalize, Joints};
use serde::Deserialize;
use std::array::from_fn;
type R<T> = Result<T, &'static str>;
include!("step/spatial.rs");
pub mod packed;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Body {
    parent: usize,
    pos: V,
    quat: Q,
    ipos: V,
    iquat: Q,
    mass: f64,
    inertia: V,
    invweight: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    body: usize,
    kind: i32,
    pos: V,
    axis: V,
    stiffness: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FixedTendon {
    coef: Vec<f64>,
    range: [f64; 2],
    k: f64,
    d: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    #[serde(default)]
    tendons: Vec<FixedTendon>,
    #[serde(default)]
    home_weights: bool,
    #[serde(default)]
    solver: solver::Solver,
    #[serde(default)]
    elliptic: bool,
    #[serde(default)]
    disable_gravity: bool,
    bodies: Vec<Body>,
    joints: Vec<Joint>,
    qpos0: Vec<f64>,
    spring: Vec<f64>,
    armature: Vec<f64>,
    damping: Vec<f64>,
    gravity: V,
    dt: f64,
    integrator: i32,
    #[serde(default)]
    pairs: Vec<contact::Pair>,
    #[serde(default)]
    drives: Vec<drive::Drive>,
    #[serde(default)]
    rules: Vec<contact::Rule>,
}
pub struct Model {
    m: Spec,
    coords: Joints,
    root: Vec<usize>,
    owner: Vec<usize>,
    parent: Vec<Option<usize>>,
    last: Vec<Option<usize>>,
}
#[derive(Clone, Debug)]
pub struct Data {
    pub ctrl: Vec<f64>,
    pub act: Vec<f64>,
    pub time: f64,
    pub q: Vec<f64>,
    pub v: Vec<f64>,
}
pub struct Forward {
    pub actuator: Vec<f64>,
    pub drive_force: Vec<f64>,
    pub act_dot: Vec<f64>,
    pub xpos: Vec<V>,
    pub xquat: Vec<Q>,
    pub mass: Vec<Vec<f64>>,
    pub bias: Vec<f64>,
    pub passive: Vec<f64>,
    pub acc: Vec<f64>,
    pub contacts: usize,
    pub constraint: Vec<f64>,
    pub cdof: Vec<S>,
    pub com: Vec<V>,
}
struct Frames {
    p: Vec<V>,
    q: Vec<Q>,
    com: Vec<V>,
    d: Vec<S>,
    inertia: Vec<I>,
}
fn valid_q(q: Q) -> bool {
    (dot(&q, &q) - 1.).abs() < 1e-8
}
impl Model {
    pub fn new(mut m: Spec) -> R<Self> {
        if m.disable_gravity {
            m.gravity = [0.; 3]
        }
        let coords = Joints::new(&m.joints.iter().map(|j| j.kind).collect::<Vec<_>>())?;
        let n = coords.nv;
        let b = m.bodies.len();
        if b == 0
            || b > 10000
            || n > 2048
            || m.qpos0.len() != coords.nq
            || m.spring.len() != coords.nq
            || m.armature.len() != n
            || m.damping.len() != n
            || !(0..=3).contains(&m.integrator)
            || m.dt <= 0.
            || m.armature.iter().chain(&m.damping).any(|x| *x < 0.)
        {
            return Err("invalid model dimensions or options");
        }
        if m.elliptic && m.solver == solver::Solver::Pgs {
            return Err("elliptic contacts require primal solver");
        }
        let mut root = vec![0; b];
        let mut owner = vec![];
        let mut parent = vec![];
        let mut last = vec![None; b];
        let mut k = 0;
        for (i, x) in m.bodies.iter().enumerate() {
            if x.parent >= i.max(1)
                || x.mass < 0.
                || x.invweight < 0.
                || x.inertia.iter().any(|a| *a < 0.)
                || !valid_q(x.quat)
                || !valid_q(x.iquat)
            {
                return Err("invalid body");
            }
            root[i] = if x.parent == 0 { i } else { root[x.parent] };
            last[i] = last[x.parent];
            let start = owner.len();
            while let Some(j) = m.joints.get(k).filter(|j| j.body == i) {
                if i == 0
                    || j.stiffness < 0.
                    || j.kind >= 2 && (dot(&j.axis, &j.axis) - 1.).abs() > 1e-8
                    || j.kind == 0
                        && (x.parent != 0
                            || start != owner.len()
                            || m.joints.get(k + 1).is_some_and(|a| a.body == i))
                {
                    return Err("invalid joint");
                }
                let (_, _, l, r) = coords.entries[k];
                for _ in 0..l + 3 * r as usize {
                    parent.push(last[i]);
                    last[i] = Some(owner.len());
                    owner.push(i)
                }
                k += 1;
            }
            if owner.len() - start > 6 {
                return Err("too many body dofs");
            }
        }
        if k != m.joints.len() {
            return Err("joint order or body");
        }
        for t in &m.tendons {
            if t.coef.len() != n
                || m.joints.iter().any(|j| j.kind < 2)
                || t.range[0] > t.range[1]
                || t.k < 0.
                || t.d < 0.
            {
                return Err("invalid fixed tendon");
            }
        }
        for x in &m.drives {
            x.validate(&m)?
        }
        for x in &m.rules {
            x.validate(&m)?
        }
        for p in &m.pairs {
            p.validate(b)?
        }
        let mut result = Self {
            m,
            coords,
            root,
            owner,
            parent,
            last,
        };
        if result.m.home_weights && (!result.m.pairs.is_empty() || !result.m.rules.is_empty()) {
            let f = result.frames(&result.m.qpos0);
            let ld = ld::Factor::new(&result.parent, &result.crb(&f))?;
            for rule in &mut result.m.rules {
                if let Some(j) = rule.limit_joint() {
                    let idx = result.coords.entries[j].1;
                    let mut row = vec![0.; n];
                    row[idx] = 1.;
                    rule.set_weight(ld.solve(row)?[idx]);
                }
            }
            let mut spin = vec![0.; b];
            let needs_eq = result.m.rules.iter().any(|r| r.limit_joint().is_none());
            for i in 1..b {
                let body = &result.m.bodies[i];
                if needs_eq {
                    let rot = result.angular(&f, i);
                    for k in 0..3 {
                        let row: Vec<_> = rot.iter().map(|x| x[k]).collect();
                        spin[i] += dot(&row, &ld.solve(row.clone())?) / 3.;
                    }
                }
                let point = add(f.p[i], rot(f.q[i], body.ipos));
                let jac = result.jac(&f, i, point);
                let mut weight = 0.;
                for k in 0..3 {
                    let row: Vec<_> = jac.iter().map(|a| a[k]).collect();
                    weight += dot(&row, &ld.solve(row.clone())?) / 3.
                }
                if body.parent == 0
                    && result
                        .m
                        .joints
                        .iter()
                        .filter(|j| j.body == i)
                        .all(|j| j.kind == 2)
                    && !result.m.bodies.iter().any(|x| x.parent == i)
                    && result.last[i].is_some()
                {
                    weight = 1. / body.mass
                }
                result.m.bodies[i].invweight = weight;
            }
            if needs_eq {
                let mut weights = vec![];
                for &(_, i, _, _) in &result.coords.entries {
                    let mut e = vec![0.; n];
                    e[i] = 1.;
                    weights.push(ld.solve(e)?[i]);
                }
                for rule in &mut result.m.rules {
                    rule.home(&weights, &spin)
                }
            }
        }
        Ok(result)
    }
    pub fn reset(&self) -> Data {
        Data {
            time: 0.,
            ctrl: vec![0.; self.m.drives.len()],
            act: vec![0.; self.na()],
            q: self.m.qpos0.clone(),
            v: vec![0.; self.coords.nv],
        }
    }
    pub fn body_poses(&self, q: &[f64]) -> R<Vec<(V, Q)>> {
        let mut q = q.to_vec();
        self.coords.normalize_quat(&mut q)?;
        let f = self.frames(&q);
        Ok(f.p.into_iter().zip(f.q).collect())
    }
    fn frames(&self, q: &[f64]) -> Frames {
        let m = &self.m;
        let b = m.bodies.len();
        let mut f = Frames {
            p: vec![[0.; 3]; b],
            q: vec![unit(0); b],
            com: vec![[0.; 3]; b],
            d: vec![[0.; 6]; self.coords.nv],
            inertia: vec![[[0.; 6]; 6]; b],
        };
        let mut anchors = vec![];
        let mut centers = vec![[0.; 3]; b];
        let mut masses = vec![0.; b];
        let mut k = 0;
        for (i, x) in m.bodies.iter().enumerate().skip(1) {
            let mut p = add(f.p[x.parent], rot(f.q[x.parent], x.pos));
            let mut u = mul(f.q[x.parent], x.quat);
            while let Some(j) = m.joints.get(k).filter(|a| a.body == i) {
                let (a, _, l, _) = self.coords.entries[k];
                let axis = rot(u, j.axis);
                let mut anchor = add(p, rot(u, j.pos));
                if j.kind == 0 {
                    p = q[a..a + 3].try_into().unwrap();
                    anchor = p;
                    u = q[a + 3..a + 7].try_into().unwrap();
                } else if j.kind == 2 {
                    p = add(p, scale(axis, q[a] - m.qpos0[a]))
                } else {
                    let local = if l == 0 {
                        q[a..a + 4].try_into().unwrap()
                    } else {
                        let (s, c) = ((q[a] - m.qpos0[a]) * 0.5).sin_cos();
                        let [x, y, z] = scale(j.axis, s);
                        [c, x, y, z]
                    };
                    u = mul(u, local);
                    p = sub(anchor, rot(u, j.pos))
                }
                anchors.push((anchor, axis));
                k += 1;
            }
            normalize(&mut u);
            f.p[i] = p;
            f.q[i] = u;
            centers[i] = add(p, rot(u, x.ipos));
            masses[i] = x.mass;
            f.com[i] = scale(centers[i], x.mass);
        }
        for i in (1..b).rev() {
            let a = m.bodies[i].parent;
            f.com[a] = add(f.com[a], f.com[i]);
            masses[a] += masses[i];
        }
        for i in 0..b {
            f.com[i] = if masses[i] > 1e-15 {
                scale(f.com[i], 1. / masses[i])
            } else {
                centers[i]
            }
        }
        for (i, x) in m.bodies.iter().enumerate().skip(1) {
            let r = sub(centers[i], f.com[self.root[i]]);
            let u = mul(f.q[i], x.iquat);
            f.inertia[i] = inertia_at(x.inertia, x.mass, r, u);
        }
        for (k, j) in m.joints.iter().enumerate() {
            let (_, s, l, spin) = self.coords.entries[k];
            let (anchor, axis) = anchors[k];
            let r = sub(f.com[self.root[j.body]], anchor);
            for h in 0..l {
                f.d[s + h] = match j.kind {
                    0 => unit(3 + h),
                    2 => pair([0.; 3], axis),
                    _ => pair(axis, cross(axis, r)),
                }
            }
            if spin {
                for h in 0..3 {
                    let a = rot(f.q[j.body], unit(h));
                    f.d[s + l + h] = pair(a, cross(a, r))
                }
            }
        }
        f
    }
    fn crb(&self, f: &Frames) -> Vec<Vec<f64>> {
        let n = self.coords.nv;
        let mut mat = vec![vec![0.; n]; n];
        let mut c = f.inertia.clone();
        for i in (1..c.len()).rev() {
            let p = self.m.bodies[i].parent;
            if p != 0 {
                for k in 0..6 {
                    c[p][k] = add(c[p][k], c[i][k])
                }
            }
        }
        for i in 0..n {
            let force = mv(&c[self.owner[i]], f.d[i]);
            let mut j = Some(i);
            while let Some(h) = j {
                mat[i][h] = dot(&force, &f.d[h]);
                mat[h][i] = mat[i][h];
                j = self.parent[h]
            }
            mat[i][i] += self.m.armature[i]
        }
        mat
    }

    // Velocity recursion and Newton-Euler bias, with optional gravity.
    fn rne(&self, f: &Frames, v: &[f64], gravity: V) -> Vec<f64> {
        let b = self.m.bodies.len();
        let mut vel = vec![[0.; 6]; b];
        let mut acc = vel.clone();
        let mut forces = vel.clone();
        acc[0] = pair([0.; 3], scale(gravity, -1.));
        let mut k = 0;
        for i in 1..b {
            let p = self.m.bodies[i].parent;
            vel[i] = vel[p];
            acc[i] = acc[p];
            while k < self.m.joints.len() && self.m.joints[k].body == i {
                let (_, s, l, r) = self.coords.entries[k];
                for (a, n) in [(s, l), (s + l, 3 * r as usize)] {
                    let mut dv = [0.; 6];
                    for h in a..a + n {
                        dv = add(dv, scale(f.d[h], v[h]))
                    }
                    acc[i] = add(acc[i], motion(vel[i], dv));
                    vel[i] = add(vel[i], dv)
                }
                k += 1;
            }
            forces[i] = add(
                mv(&f.inertia[i], acc[i]),
                force(vel[i], mv(&f.inertia[i], vel[i])),
            );
        }
        for i in (1..b).rev() {
            let p = self.m.bodies[i].parent;
            forces[p] = add(forces[p], forces[i])
        }
        self.owner
            .iter()
            .enumerate()
            .map(|(h, &i)| dot(&f.d[h], &forces[i]))
            .collect()
    }
    fn jac(&self, f: &Frames, body: usize, point: V) -> Vec<V> {
        let mut jac = vec![[0.; 3]; self.coords.nv];
        let mut j = self.last[body];
        let r = sub(point, f.com[self.root[body]]);
        while let Some(i) = j {
            jac[i] = add(lin(f.d[i]), cross(ang(f.d[i]), r));
            j = self.parent[i]
        }
        jac
    }
    pub fn jacobian(&self, q: &[f64], body: usize, point: V) -> R<Vec<V>> {
        if body >= self.root.len() {
            return Err("body index");
        }
        let mut q = q.to_vec();
        self.coords.normalize_quat(&mut q)?;
        Ok(self.jac(&self.frames(&q), body, point))
    }
    fn eval(&self, d: &Data, applied: &[f64], advance: bool) -> R<Forward> {
        let n = self.coords.nv;
        if d.v.len() != n
            || applied.len() != n
            || !d.time.is_finite()
            || d.q
                .iter()
                .chain(&d.v)
                .chain(applied)
                .any(|x| !x.is_finite())
        {
            return Err("invalid state or input");
        }
        let mut q = d.q.clone();
        self.coords.normalize_quat(&mut q)?;
        let f = self.frames(&q);
        let mass = self.crb(&f);
        let bias = self.rne(&f, &d.v, self.m.gravity);
        let dx = self.coords.differentiate_pos(&self.m.spring, &q, 1.)?;
        let mut passive = vec![0.; n];
        for (j, &(_, s, l, r)) in self.coords.entries.iter().enumerate() {
            for i in s..s + l + 3 * r as usize {
                passive[i] = -self.m.damping[i] * d.v[i] - self.m.joints[j].stiffness * dx[i]
            }
        }
        for t in &self.m.tendons {
            let x = dot(&t.coef, &q);
            let f = t.k * (x.clamp(t.range[0], t.range[1]) - x) - t.d * dot(&t.coef, &d.v);
            for i in 0..n {
                passive[i] += f * t.coef[i]
            }
        }
        let drive = self.drives(d, &f)?;
        let mut rhs: Vec<_> = (0..n)
            .map(|i| drive.force[i] + applied[i] + passive[i] - bias[i])
            .collect();
        let (contacts, constraint) = self.contacts(&f, &mass, &rhs, &d.v, &q)?;
        for i in 0..n {
            rhs[i] += constraint[i]
        }
        let mut lhs = mass.clone();
        if advance && self.m.integrator != 1 {
            let h = self.m.dt;
            for i in 0..n {
                lhs[i][i] += h
                    * (self.m.damping[i]
                        - if self.m.integrator >= 2 {
                            drive.derivative[i]
                        } else {
                            0.
                        })
            }
            if self.m.integrator >= 2 {
                for t in &self.m.tendons {
                    for i in 0..n {
                        let mut j = Some(i);
                        while let Some(k) = j {
                            let a = h * t.d * t.coef[i] * t.coef[k];
                            lhs[i][k] += a;
                            if k != i {
                                lhs[k][i] += a
                            }
                            j = self.parent[k]
                        }
                    }
                }
            }
            if self.m.integrator == 2 {
                // Bias at fixed position is quadratic in velocity. Polarization
                // yields its exact directional derivative in real arithmetic.
                for j in 0..n {
                    let mut v = d.v.clone();
                    v[j] += 1.;
                    let a = self.rne(&f, &v, [0.; 3]);
                    v[j] -= 2.;
                    let b = self.rne(&f, &v, [0.; 3]);
                    for i in 0..n {
                        lhs[i][j] += 0.5 * h * (a[i] - b[i])
                    }
                }
            }
        }
        let acc = if advance && self.m.integrator == 2 {
            solve(lhs, rhs)?
        } else {
            ld::Factor::new(&self.parent, &lhs)?.solve(rhs)?
        };
        Ok(Forward {
            actuator: drive.force,
            drive_force: drive.scalar,
            act_dot: drive.da,
            xpos: f.p,
            xquat: f.q,
            mass,
            bias,
            passive,
            acc,
            contacts,
            constraint,
            cdof: f.d,
            com: f.com,
        })
    }
    pub fn smooth(&self, d: &Data) -> R<Forward> {
        if d.v.len() != self.coords.nv {
            return Err("velocity length");
        }
        let mut q = d.q.clone();
        self.coords.normalize_quat(&mut q)?;
        let f = self.frames(&q);
        let mass = self.crb(&f);
        let bias = self.rne(&f, &d.v, self.m.gravity);
        Ok(Forward {
            xpos: f.p,
            xquat: f.q,
            mass,
            bias,
            passive: vec![],
            actuator: vec![],
            drive_force: vec![],
            act_dot: vec![],
            acc: vec![],
            contacts: 0,
            constraint: vec![],
            cdof: f.d,
            com: f.com,
        })
    }
    pub fn forward(&self, d: &Data, applied: &[f64]) -> R<Forward> {
        self.eval(d, applied, false)
    }
    pub fn step(&self, d: &mut Data, applied: &[f64]) -> R<()> {
        let h = self.m.dt;
        let mut next = d.clone();
        let initial = self.eval(d, applied, true)?;
        let mut a = initial.acc;
        let mut da = initial.act_dot;
        if self.m.integrator == 1 {
            let mut sum_da = da.clone();
            let mut sum_v = d.v.clone();
            let mut sum_a = a.clone();
            let mut v = d.v.clone();
            for (t, w) in [(0.5, 2.), (0.5, 2.), (1., 1.)] {
                let mut mid = d.clone();
                self.coords.integrate_pos(&mut mid.q, &v, h * t)?;
                for i in 0..v.len() {
                    v[i] = d.v[i] + h * t * a[i];
                    sum_v[i] += w * v[i]
                }
                mid.v.clone_from(&v);
                mid.time += t * h;
                for (x, dx) in mid.act.iter_mut().zip(&da) {
                    *x += t * h * dx
                }
                let stage = self.eval(&mid, applied, false)?;
                a = stage.acc;
                da = stage.act_dot;
                for (s, r) in sum_da.iter_mut().zip(&da) {
                    *s += w * r
                }
                for i in 0..a.len() {
                    sum_a[i] += w * a[i]
                }
            }
            for i in 0..v.len() {
                next.v[i] += h * (sum_a[i] / 6.);
                v[i] = sum_v[i] / 6.
            }
            da = sum_da.into_iter().map(|x| x / 6.).collect();
            self.coords.integrate_pos(&mut next.q, &v, h)?;
        } else {
            for (v, x) in next.v.iter_mut().zip(a) {
                *v += h * x
            }
            self.coords.integrate_pos(&mut next.q, &next.v, h)?
        }
        self.advance_act(&mut next, &da);
        next.time += h;
        if !next.time.is_finite()
            || next
                .q
                .iter()
                .chain(&next.v)
                .chain(&next.act)
                .any(|x| !x.is_finite())
        {
            return Err("nonfinite step");
        }
        *d = next;
        Ok(())
    }
}
// Dense pivoted solve in place of the upstream sparse factorization.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> R<Vec<f64>> {
    let n = b.len();
    for k in 0..n {
        let mut p = k;
        for i in k + 1..n {
            if a[i][k].abs() > a[p][k].abs() {
                p = i
            }
        }
        a.swap(k, p);
        b.swap(k, p);
        if a[k][k].abs() < 1e-15 {
            return Err("singular inertia");
        }
        for i in k + 1..n {
            let s = a[i][k] / a[k][k];
            for j in k + 1..n {
                a[i][j] -= s * a[k][j]
            }
            b[i] -= s * b[k]
        }
    }
    for i in (0..n).rev() {
        b[i] = (b[i] - dot(&a[i][i + 1..], &b[i + 1..])) / a[i][i];
        if !b[i].is_finite() {
            return Err("nonfinite solution");
        }
    }
    Ok(b)
}
mod cholesky;
mod contact;
mod drive;
mod ld;
mod solver;

#[cfg(test)]
mod tests {
    use super::*;
    fn slide() -> Spec {
        let body = |mass| Body {
            parent: 0,
            pos: [0.; 3],
            quat: unit(0),
            ipos: [0.; 3],
            iquat: unit(0),
            mass,
            inertia: [mass; 3],
            invweight: mass,
        };
        Spec {
            disable_gravity: false,
            home_weights: false,
            tendons: vec![],
            solver: solver::Solver::Pgs,
            elliptic: false,
            bodies: vec![body(0.), body(1.)],
            joints: vec![Joint {
                body: 1,
                kind: 2,
                pos: [0.; 3],
                axis: unit(2),
                stiffness: 0.,
            }],
            qpos0: vec![0.],
            spring: vec![0.],
            armature: vec![0.],
            damping: vec![0.],
            gravity: [0., 0., -10.],
            dt: 0.01,
            integrator: 0,
            pairs: vec![],
            drives: vec![],
            rules: vec![],
        }
    }
    #[test]
    fn gravity_step_and_independent_reset() {
        for mode in 0..4 {
            let mut spec = slide();
            spec.integrator = mode;
            let model = Model::new(spec).unwrap();
            let mut a = model.reset();
            let b = model.reset();
            model.step(&mut a, &[0.]).unwrap();
            assert_eq!(b.q, [0.]);
            assert_eq!(b.v, [0.]);
            assert_eq!(b.time, 0.);
            assert!((a.v[0] + 0.1).abs() < 1e-14);
            assert!((a.q[0] + if mode == 1 { 0.0005 } else { 0.001 }).abs() < 1e-14);
            assert_eq!(a.time, 0.01);
        }
    }
    #[test]
    fn invalid_step_is_atomic() {
        let m = Model::new(slide()).unwrap();
        let mut d = m.reset();
        assert!(m.step(&mut d, &[]).is_err());
        assert!(m.step(&mut d, &[f64::NAN]).is_err());
        assert_eq!((d.time, d.q, d.v), (0., vec![0.], vec![0.]));
    }
    #[test]
    fn reject_bad_topology() {
        let mut spec = slide();
        spec.bodies[1].parent = 1;
        assert!(Model::new(spec).is_err());
        let mut spec = slide();
        spec.joints[0].body = 2;
        assert!(Model::new(spec).is_err());
    }
}
