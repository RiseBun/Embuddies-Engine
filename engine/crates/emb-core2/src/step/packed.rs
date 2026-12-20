// Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Fixed capacity Rust port of engine_core_smooth.c and engine_forward.c.
// The same functions compile on the CPU and as a no_std PTX kernel.
use core::array::from_fn;
include!("spatial.rs");
const B: usize = 32;
const N: usize = 16;
const U: usize = 32;
type Row = [f64; N];
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct BodyRow {
    parent: usize,
    root: usize,
    pos: V,
    quat: Q,
    ipos: V,
    iquat: Q,
    mass: f64,
    inertia: V,
}
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct JointRow {
    body: usize,
    parent: usize,
    kind: usize,
    pos: V,
    axis: V,
    q0: f64,
    spring: f64,
    k: f64,
    d: f64,
    arm: f64,
}
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct DriveRow {
    index: usize,
    gear: f64,
    gain: V,
    bias: V,
    ctrl: [f64; 2],
    force: [f64; 2],
}
#[derive(Default)]
#[repr(C)]
pub struct Packed {
    last: [usize; B],
    contacts: [PairRow; C],
    npair: usize,
    nlimit: usize,
    limits: [Limit; N],
    tendons: [Tendon; N],
    nt: usize,
    nb: usize,
    n: usize,
    nu: usize,
    method: usize,
    h: f64,
    gravity: V,
    bodies: [BodyRow; B],
    joints: [JointRow; N],
    drives: [DriveRow; U],
}
struct Work {
    p: [V; B],
    u: [Q; B],
    origin: [V; B],
    axis: [S; N],
    inertia: [I; B],
}
#[cfg(not(target_arch = "nvptx64"))]
fn trig(x: f64) -> (f64, f64) {
    x.sin_cos()
}
#[cfg(not(target_arch = "nvptx64"))]
fn root64(x: f64) -> f64 {
    x.sqrt()
}
#[cfg(target_arch = "nvptx64")]
use crate::{root64, trig};
impl Packed {
    pub fn dims(&self) -> (usize, usize) {
        (self.n, self.nu)
    }
    // Forward kinematics followed by subtree COM recentering and spatial inertia.
    fn frames(&self, q: &Row, w: &mut Work) -> bool {
        let mut p = [[0.; 3]; B];
        let mut u = [[1., 0., 0., 0.]; B];
        let mut centers = p;
        let mut com = p;
        let mut mass = [0.; B];
        let mut k = 0;
        for i in 1..self.nb {
            let b = &self.bodies[i];
            let mut x = add(p[b.parent], rot(u[b.parent], b.pos));
            let mut r = mul(u[b.parent], b.quat);
            while k < self.n && self.joints[k].body == i {
                let j = &self.joints[k];
                let anchor = add(x, rot(r, j.pos));
                let axis = rot(r, j.axis);
                let delta = q[k] - j.q0;
                if j.kind == 2 {
                    x = add(x, scale(axis, delta));
                    w.axis[k] = pair([0.; 3], axis)
                } else {
                    if delta.abs() > 1e6 {
                        return false;
                    }
                    let (s, c) = trig(delta * 0.5);
                    let [a, b, d] = scale(j.axis, s);
                    r = mul(r, [c, a, b, d]);
                    x = sub(anchor, rot(r, j.pos));
                    w.axis[k] = pair(axis, anchor)
                }
                k += 1;
            }
            let len = root64(dot(&r, &r));
            if (len - 1.).abs() > 1e-15 {
                r = scale(r, 1. / len)
            }
            p[i] = x;
            u[i] = r;
            centers[i] = add(x, rot(r, b.ipos));
            mass[i] = b.mass;
            com[i] = scale(centers[i], b.mass);
        }
        for i in (1..self.nb).rev() {
            let parent = self.bodies[i].parent;
            com[parent] = add(com[parent], com[i]);
            mass[parent] += mass[i]
        }
        for i in 1..self.nb {
            if mass[i] > 1e-15 {
                com[i] = scale(com[i], 1. / mass[i])
            } else {
                com[i] = centers[i]
            }
        }
        for i in 1..self.nb {
            let b = &self.bodies[i];
            let r = sub(centers[i], com[b.root]);
            let a = mul(u[i], b.iquat);
            w.inertia[i] = inertia_at(b.inertia, b.mass, r, a);
        }
        for i in 0..self.n {
            let j = &self.joints[i];
            if j.kind == 3 {
                let axis = ang(w.axis[i]);
                w.axis[i] = pair(
                    axis,
                    cross(axis, sub(com[self.bodies[j.body].root], lin(w.axis[i]))),
                )
            }
        }
        for i in 0..self.nb {
            w.p[i] = p[i];
            w.u[i] = u[i];
            w.origin[i] = com[self.bodies[i].root]
        }
        true
    }
    fn rne(&self, w: &Work, v: &Row, g: V) -> Row {
        let mut vel = [[0.; 6]; B];
        let mut acc = vel;
        let mut frc = vel;
        acc[0] = pair([0.; 3], scale(g, -1.));
        let mut k = 0;
        for i in 1..self.nb {
            let p = self.bodies[i].parent;
            vel[i] = vel[p];
            acc[i] = acc[p];
            while k < self.n && self.joints[k].body == i {
                let dv = scale(w.axis[k], v[k]);
                acc[i] = add(acc[i], motion(vel[i], dv));
                vel[i] = add(vel[i], dv);
                k += 1
            }
            frc[i] = add(
                mv(&w.inertia[i], acc[i]),
                force(vel[i], mv(&w.inertia[i], vel[i])),
            );
        }
        for i in (1..self.nb).rev() {
            let p = self.bodies[i].parent;
            frc[p] = add(frc[p], frc[i])
        }
        let mut result = [0.; N];
        for i in 0..self.n {
            result[i] = dot(&frc[self.joints[i].body], &w.axis[i])
        }
        result
    }
    #[inline(never)]
    fn eval(&self, q: &Row, v: &Row, command: &[f64], rhs: &mut Row) -> bool {
        let mut w = Work {
            p: [[0.; 3]; B],
            u: [[0.; 4]; B],
            origin: [[0.; 3]; B],
            axis: [[0.; 6]; N],
            inertia: [[[0.; 6]; 6]; B],
        };
        if !self.frames(q, &mut w) {
            return false;
        }
        let bias = self.rne(&w, v, self.gravity);
        let mut m = [[0.; N]; N];
        let mut derivative = [[0.; N]; N];
        if self.method == 2 {
            for j in 0..self.n {
                let mut tmp = *v;
                tmp[j] += 1.;
                let a = self.rne(&w, &tmp, [0.; 3]);
                tmp[j] -= 2.;
                let b = self.rne(&w, &tmp, [0.; 3]);
                for i in 0..self.n {
                    derivative[i][j] = 0.5 * self.h * (a[i] - b[i])
                }
            }
        }
        // Reuse the inertia workspace for composite rigid bodies.
        for i in (1..self.nb).rev() {
            let p = self.bodies[i].parent;
            if p != 0 {
                for k in 0..6 {
                    w.inertia[p][k] = add(w.inertia[p][k], w.inertia[i][k])
                }
            }
        }
        for i in 0..self.n {
            let j = &self.joints[i];
            let f = mv(&w.inertia[j.body], w.axis[i]);
            let mut a = i;
            while a < self.n {
                let val = dot(&f, &w.axis[a]);
                m[i][a] += val;
                if i != a {
                    m[a][i] += val
                }
                a = self.joints[a].parent;
            }
            m[i][i] += j.arm;

            rhs[i] = command[i] - j.d * v[i] - j.k * (q[i] - j.spring) - bias[i];
        }
        for k in 0..self.nu {
            let a = &self.drives[k];
            let i = a.index;
            let raw = command[self.n + k];
            let ctrl = raw.max(a.ctrl[0]).min(a.ctrl[1]);
            let input = [1., a.gear * q[i], a.gear * v[i]];
            let f = dot(&a.gain, &input) * ctrl + dot(&a.bias, &input);
            rhs[i] += a.gear * f.max(a.force[0]).min(a.force[1]);
        }
        for k in 0..self.nt {
            let t = &self.tendons[k];
            let x = dot(q, &t.coef);
            let f = t.k * (x.max(t.lower).min(t.upper) - x) - t.d * dot(v, &t.coef);
            for i in 0..self.n {
                rhs[i] += t.coef[i] * f
            }
        }
        if self.npair + self.nlimit > 0 && !self.constrain(&w, &m, rhs, v, q) {
            return false;
        }
        if self.method != 1 {
            for i in 0..self.n {
                m[i][i] += self.h * self.joints[i].d
            }
        }
        if self.method >= 2 {
            for k in 0..self.nu {
                let a = &self.drives[k];
                let i = a.index;
                m[i][i] -= self.h * a.gear * a.gear * (a.gain[2] * command[self.n + k] + a.bias[2])
            }
            for k in 0..self.nt {
                let t = &self.tendons[k];
                for i in 0..self.n {
                    let mut j = i;
                    while j < self.n {
                        let d = self.h * t.d * t.coef[i] * t.coef[j];
                        m[i][j] += d;
                        if i != j {
                            m[j][i] += d
                        }
                        j = self.joints[j].parent
                    }
                }
            }
        }
        if self.method == 2 {
            for i in 0..self.n {
                for j in 0..self.n {
                    m[i][j] += derivative[i][j]
                }
            }
        }
        if self.method == 2 {
            // Pivoted solve for nonsymmetric implicit system.
            for k in 0..self.n {
                let mut p = k;
                for i in k + 1..self.n {
                    if m[i][k].abs() > m[p][k].abs() {
                        p = i
                    }
                }
                if p != k {
                    for j in k..self.n {
                        let t = m[k][j];
                        m[k][j] = m[p][j];
                        m[p][j] = t
                    }
                    rhs.swap(k, p)
                }
                if m[k][k].abs() < 1e-15 {
                    return false;
                }
                for i in k + 1..self.n {
                    let r = m[i][k] / m[k][k];
                    for j in k + 1..self.n {
                        m[i][j] -= r * m[k][j]
                    }
                    rhs[i] -= r * rhs[k]
                }
            }
            for i in (0..self.n).rev() {
                for j in i + 1..self.n {
                    rhs[i] -= m[i][j] * rhs[j]
                }
                rhs[i] /= m[i][i]
            }
        } else {
            // mj_factorI, mj_solveLD: reverse LDL using the ancestor pattern.
            for k in (0..self.n).rev() {
                if m[k][k] <= 0. {
                    return false;
                }
                let inv = 1. / m[k][k];
                let mut i = self.joints[k].parent;
                while i < self.n {
                    let tmp = m[k][i] * inv;
                    let mut j = i;
                    while j < self.n {
                        m[i][j] -= tmp * m[k][j];
                        j = self.joints[j].parent
                    }
                    m[k][i] = tmp;
                    rhs[i] -= tmp * rhs[k];
                    i = self.joints[i].parent
                }
            }
            for i in 0..self.n {
                rhs[i] /= m[i][i];
                let mut j = self.joints[i].parent;
                while j < self.n {
                    rhs[i] -= m[i][j] * rhs[j];
                    j = self.joints[j].parent
                }
            }
        }
        true
    }
    pub fn step(&self, state: &mut [f64], command: &[f64]) -> bool {
        if state.len() != 2 * self.n || command.len() != self.n + self.nu {
            return false;
        }
        let mut q = [0.; N];
        let mut v = q;
        let mut a = q;
        let h = self.h;
        for i in 0..self.n {
            q[i] = state[i];
            v[i] = state[self.n + i]
        }
        if !self.eval(&q, &v, command, &mut a) {
            return false;
        }
        if self.method == 1 {
            let mut dq = v;
            let mut dv = a;
            let mut stage = v;
            for k in 1..4 {
                let t = if k == 3 { h } else { 0.5 * h };
                let weight = if k == 3 { 1. } else { 2. };
                let mut pos = q;
                for i in 0..self.n {
                    pos[i] += t * stage[i];
                    stage[i] = v[i] + t * a[i];
                    dq[i] += weight * stage[i]
                }
                if !self.eval(&pos, &stage, command, &mut a) {
                    return false;
                }
                for i in 0..self.n {
                    dv[i] += weight * a[i]
                }
            }
            for i in 0..self.n {
                q[i] += h * (dq[i] / 6.);
                v[i] += h * (dv[i] / 6.)
            }
        } else {
            for i in 0..self.n {
                v[i] += h * a[i];
                q[i] += h * v[i]
            }
        }
        for i in 0..self.n {
            if !q[i].is_finite() || !v[i].is_finite() {
                return false;
            }
        }
        for i in 0..self.n {
            state[i] = q[i];
            state[self.n + i] = v[i]
        }
        true
    }
}

#[cfg(not(target_arch = "nvptx64"))]
impl super::Model {
    pub fn pack(&self) -> Result<Packed, &'static str> {
        let m = &self.m;
        if m.drives.iter().any(|d| d.crank.is_some()) {
            return Err("slider-crank requires general CPU path");
        }
        if m.bodies.len() > B || m.joints.is_empty() || m.joints.len() > N || m.drives.len() > U {
            return Err("packed capacity: 1..16 joints, 32 bodies including world and 32 drives");
        }
        if m.rules.len() > N
            || m.pairs.len() + 2 * m.rules.len() > C
            || m.tendons.len() > N
            || m.joints.iter().any(|j| j.kind < 2)
            || self.na() != 0
        {
            return Err(
                "packed step requires hinge/slide, stateless drives, no equalities, up to 16 contact/limit rows and 16 tendons",
            );
        }
        let mut out = Packed {
            nb: m.bodies.len(),
            n: m.joints.len(),
            nu: m.drives.len(),
            method: m.integrator as usize,
            h: m.dt,
            gravity: m.gravity,
            ..Default::default()
        };
        out.nlimit = m.rules.len();
        for (i, rule) in m.rules.iter().enumerate() {
            let (idx, range, margin, weight) = rule.packed_limit()?;
            out.limits[i] = Limit {
                idx,
                range,
                margin,
                weight,
            }
        }
        out.nt = m.tendons.len();
        out.npair = m.pairs.len();
        for (i, t) in m.tendons.iter().enumerate() {
            let mut coef = [0.; N];
            coef[..out.n].copy_from_slice(&t.coef);
            out.tendons[i] = Tendon {
                coef,
                lower: t.range[0],
                upper: t.range[1],
                k: t.k,
                d: t.d,
            }
        }
        for (i, p) in m.pairs.iter().enumerate() {
            let (a, b, pa, pb, normal, ra, rb) = p.primitive()?;
            out.contacts[i] = PairRow {
                a,
                b,
                pa,
                pb,
                normal,
                ra,
                rb,
                weight: m.bodies[a].invweight + m.bodies[b].invweight,
            }
        }
        for (i, b) in m.bodies.iter().enumerate() {
            out.last[i] = self.last[i].unwrap_or(N);
            out.bodies[i] = BodyRow {
                parent: b.parent,
                root: self.root[i],
                pos: b.pos,
                quat: b.quat,
                ipos: b.ipos,
                iquat: b.iquat,
                mass: b.mass,
                inertia: b.inertia,
            }
        }
        for (i, j) in m.joints.iter().enumerate() {
            out.joints[i] = JointRow {
                body: j.body,
                parent: self.parent[i].unwrap_or(N),
                kind: j.kind as usize,
                pos: j.pos,
                axis: j.axis,
                q0: m.qpos0[i],
                spring: m.spring[i],
                k: j.stiffness,
                d: m.damping[i],
                arm: m.armature[i],
            }
        }
        for (i, d) in m.drives.iter().enumerate() {
            let range = [-f64::MAX, f64::MAX];
            out.drives[i] = DriveRow {
                index: d.joint,
                gear: d.gear,
                gain: d.gain,
                bias: d.bias,
                ctrl: d.control.unwrap_or(range),
                force: d.force.unwrap_or(range),
            }
        }
        Ok(out)
    }
}

// MuJoCo 3.3.1 primitive contacts, KBIP and dual projected Gauss-Seidel.
// Only zero-margin, condim=1 and the default impedance are packed.
const C: usize = 16;
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct PairRow {
    a: usize,
    b: usize,
    pa: V,
    pb: V,
    normal: V,
    ra: f64,
    rb: f64,
    weight: f64,
}
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Tendon {
    coef: Row,
    lower: f64,
    upper: f64,
    k: f64,
    d: f64,
}
impl Packed {
    fn jac_add(&self, w: &Work, body: usize, point: V, direction: V, row: &mut Row) {
        let offset = sub(point, w.origin[body]);
        let mut j = self.last[body];
        while j < self.n {
            let s = w.axis[j];
            row[j] += dot(&direction, &add(lin(s), cross(ang(s), offset)));
            j = self.joints[j].parent
        }
    }
    #[inline(never)]
    fn constrain(&self, w: &Work, m: &[Row; N], rhs: &mut Row, v: &Row, q: &Row) -> bool {
        let mut rows = [[0.; N]; C];
        let mut r = [0.; C];
        let mut target = [0.; C];
        let mut n = 0;
        let mut gain = |n: usize, gap: f64, weight: f64, row: &Row| {
            let x = (-gap / 0.001).min(1.);
            let imp = 0.9
                + 0.05
                    * if x <= 0.5 {
                        2. * x * x
                    } else {
                        1. - 2. * (1. - x) * (1. - x)
                    };
            let t = 0.02f64.max(2. * self.h) * 0.95;
            target[n] = -2. / t * dot(row, v) - imp * gap / (t * t);
            r[n] = ((1. - imp) * weight / imp).max(1e-15);
        };
        for h in 0..self.nlimit {
            let l = &self.limits[h];
            for k in 0..2 {
                let side = if k == 0 { -1. } else { 1. };
                let gap = side * (l.range[k] - q[l.idx]) - l.margin;
                if gap < 0. {
                    rows[n][l.idx] = -side;
                    gain(n, gap, l.weight, &rows[n]);
                    n += 1
                }
            }
        }
        for h in 0..self.npair {
            let p = &self.contacts[h];
            let a = add(w.p[p.a], rot(w.u[p.a], p.pa));
            let b = add(w.p[p.b], rot(w.u[p.b], p.pb));
            let diff = sub(b, a);
            let mut normal = rot(w.u[p.a], p.normal);
            let dist = if p.ra == 0. {
                dot(&normal, &diff)
            } else {
                let len = root64(dot(&diff, &diff));
                normal = if len < 1e-15 {
                    unit(0)
                } else {
                    scale(diff, 1. / len)
                };
                len
            };
            let gap = dist - p.ra - p.rb;
            if gap >= 0. {
                continue;
            }
            let point = sub(b, scale(normal, p.rb + 0.5 * gap));
            self.jac_add(w, p.b, point, normal, &mut rows[n]);
            self.jac_add(w, p.a, point, scale(normal, -1.), &mut rows[n]);
            gain(n, gap, p.weight, &rows[n]);
            n += 1;
        }
        if n == 0 {
            return true;
        }
        let mut ld = *m;
        for k in (0..self.n).rev() {
            if ld[k][k] <= 0. {
                return false;
            }
            for i in (0..k).rev() {
                let t = ld[k][i] / ld[k][k];
                for j in 0..=i {
                    ld[i][j] -= t * ld[k][j]
                }
                ld[k][i] = t
            }
        }
        let solve = |mut x: Row| {
            for i in (0..self.n).rev() {
                for j in 0..i {
                    x[j] -= ld[i][j] * x[i]
                }
            }
            for i in 0..self.n {
                x[i] /= ld[i][i];
                for j in 0..i {
                    x[i] -= ld[i][j] * x[j]
                }
            }
            x
        };
        let free = solve(*rhs);
        let mut ar = [[0.; C]; C];
        for i in 0..n {
            let y = solve(rows[i]);
            target[i] -= dot(&rows[i], &free);
            for j in 0..n {
                ar[i][j] = dot(&rows[j], &y)
            }
            ar[i][i] += r[i]
        }
        let mut lambda = [0.; C];
        for _ in 0..1000 {
            let mut change = 0f64;
            let mut peak = 0f64;
            for i in 0..n {
                let val = (lambda[i] + (target[i] - dot(&ar[i], &lambda)) / ar[i][i]).max(0.);
                change = change.max((val - lambda[i]).abs());
                peak = peak.max(val);
                lambda[i] = val;
            }
            if change <= 1e-13 * (1. + peak) {
                for i in 0..n {
                    for j in 0..self.n {
                        rhs[j] += rows[i][j] * lambda[i]
                    }
                }
                return true;
            }
        }
        false
    }
}

#[derive(Default, Clone, Copy)]
#[repr(C)]
struct Limit {
    idx: usize,
    range: [f64; 2],
    margin: f64,
    weight: f64,
}
