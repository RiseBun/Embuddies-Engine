// Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Modified from engine_collision_primitive.c, engine_core_constraint.c
// and engine_solver.c. Explicit compiled pairs, pyramidal dual PGS.
use super::*;
mod convex;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pair {
    a: usize,
    b: usize,
    pa: V,
    pb: V,
    normal: Option<V>,
    shape: Option<Shape>,
    orientation: Option<Q>,
    ra: f64,
    rb: f64,
    friction: Option<f64>,
    impratio: f64,
    solref: [f64; 2],
    solimp: [f64; 5],
}
impl Pair {
    pub(super) fn primitive(&self) -> R<(usize, usize, V, V, V, f64, f64)> {
        if self.shape.is_some()
            || self.friction.is_some()
            || self.solref != [0.02, 1.]
            || self.solimp != [0.9, 0.95, 0.001, 0.5, 2.]
        {
            return Err("packed contacts require frictionless sphere/plane primitives with default solver parameters");
        }
        Ok((
            self.a,
            self.b,
            self.pa,
            self.pb,
            self.normal.unwrap_or([0.; 3]),
            self.ra,
            self.rb,
        ))
    }
    pub(super) fn validate(&self, n: usize) -> R<()> {
        if self.a >= n
            || self.b >= n
            || self.a == self.b
            || self.normal.is_some_and(|x| (dot(&x, &x) - 1.).abs() > 1e-8)
            || self.normal.is_some() && self.ra != 0.
            || self.normal.is_none()
                && self.ra <= 0.
                && !matches!(self.shape, Some(Shape::Hull { .. }))
            || self.orientation.is_some_and(|q| !valid_q(q))
            || match self.shape {
                Some(Shape::Boxes { first, second, qa }) => {
                    self.normal.is_some()
                        || !valid_q(qa)
                        || first.iter().chain(&second).any(|x| *x <= 0.)
                }
                Some(Shape::Segments { ha, hb, qa, .. }) => {
                    self.normal.is_some() || ha < 0. || hb < 0. || !valid_q(qa) || self.rb <= 0.
                }
                Some(Shape::Hull {
                    ref vertices,
                    ref other,
                    radius,
                }) => {
                    vertices.len() < 4
                        || radius <= 0.
                        || other.as_ref().is_some_and(|x| x.len() < 4)
                        || other.is_some() == self.normal.is_some()
                }
                Some(Shape::Box { extent }) => extent.iter().any(|x| *x <= 0.),
                Some(Shape::Cylinder { half }) => {
                    self.normal.is_none() || half <= 0. || self.rb <= 0.
                }
                Some(Shape::Capsule { half }) => half <= 0. || self.rb <= 0.,
                None => self.rb <= 0.,
            }
            || self.friction.is_some_and(|x| x <= 0.)
            || self.impratio <= 0.
            || !params_ok(self.solimp, self.solref)
        {
            return Err("unsupported contact parameters");
        }
        Ok(())
    }
}
fn impedance(solimp: [f64; 5], gap: f64) -> f64 {
    let [a, b, width, mid, p] = solimp;
    if width <= 1e-15 || a == b {
        return (a + b) * 0.5;
    }
    let x = (gap.abs() / width).min(1.);
    let y = if x <= mid {
        x.powf(p) / mid.powf(p - 1.)
    } else {
        1. - (1. - x).powf(p) / (1. - mid).powf(p - 1.)
    };
    a + y * (b - a)
}
impl Model {
    pub(super) fn contacts(
        &self,
        f: &Frames,
        mass: &[Vec<f64>],
        rhs: &[f64],
        v: &[f64],
        q: &[f64],
    ) -> R<(usize, Vec<f64>)> {
        let mut rows = vec![];
        let mut reg = vec![];
        let mut target = vec![];
        let mut count = 0;
        let ne = self.rules(f, q, v, &mut rows, &mut reg, &mut target);
        let mut cones = vec![(0., 0.); rows.len()];
        for p in &self.m.pairs {
            for Hit {
                normal,
                point,
                gap,
                tangent,
            } in p.hits(f)?
            {
                count += 1;
                if gap >= 0. {
                    continue;
                }
                let ja = self.jac(f, p.a, point);
                let jb = self.jac(f, p.b, point);
                let mut directions = vec![normal];
                let mut diag = self.m.bodies[p.a].invweight + self.m.bodies[p.b].invweight;
                if let Some(mu) = p.friction {
                    let y = if normal[1].abs() < 0.5 {
                        unit(1)
                    } else {
                        unit(2)
                    };
                    let y = tangent.unwrap_or(y);
                    let mut t = sub(y, scale(normal, dot(&normal, &y)));
                    normalize(&mut t);
                    if self.m.elliptic {
                        directions.extend([t, cross(normal, t)])
                    } else {
                        directions.clear();
                        for axis in [t, cross(normal, t)] {
                            for sign in [1., -1.] {
                                directions.push(add(normal, scale(axis, mu * sign)))
                            }
                        }
                        diag *= 1. + mu * mu;
                    }
                }
                let (k, damp, ratio) = gains(p.solimp, p.solref, gap, self.m.dt);
                let mut r = (ratio * diag).max(1e-15);
                if let Some(mu) = p.friction {
                    if !self.m.elliptic {
                        r *= 2. * mu * mu / p.impratio
                    }
                }

                for (idx, dir) in directions.into_iter().enumerate() {
                    let j: Vec<_> = jb
                        .iter()
                        .zip(&ja)
                        .map(|(&x, &y)| dot(&sub(x, y), &dir))
                        .collect();
                    let tangent = self.m.elliptic && idx > 0;
                    cones.push(if self.m.elliptic && idx == 0 {
                        let mu = p.friction.unwrap_or(0.);
                        (mu, mu / p.impratio.sqrt())
                    } else {
                        (0., 0.)
                    });
                    target.push(-damp * dot(&j, v) - if tangent { 0. } else { k * gap });
                    reg.push(if tangent { r / p.impratio } else { r });
                    if rows.len() >= 16384 || (rows.len() + 1) * v.len() > 8 * 1024 * 1024 {
                        return Err("constraint workspace limit");
                    }
                    rows.push(j);
                }
            }
        }
        let mut result = vec![0.; v.len()];
        let n = rows.len();
        if n == 0 {
            return Ok((count, result));
        }
        if n > 1024 && self.m.solver == solver::Solver::Pgs || n > 16384 {
            return Err("dense contact capacity");
        }
        let factor = ld::Factor::new(&self.parent, mass)?;
        let smooth = factor.solve(rhs.to_vec())?;
        if self.m.solver != solver::Solver::Pgs {
            let system = solver::System {
                j: &rows,
                r: &reg,
                target: &target,
                ne,
                cones: &cones,
            };
            return Ok((
                count,
                system.primal(
                    mass,
                    &factor,
                    &smooth,
                    self.m.solver == solver::Solver::Newton,
                )?,
            ));
        }
        let mut ar = vec![vec![0.; n]; n];
        for i in 0..n {
            let x = factor.solve(rows[i].clone())?;
            for j in 0..n {
                ar[i][j] = dot(&rows[j], &x)
            }
            ar[i][i] += reg[i];
            target[i] -= dot(&rows[i], &smooth)
        }
        let mut lambda = vec![0.; n];
        for _ in 0..2000 {
            let mut change = 0f64;
            let mut peak = 0f64;
            for i in 0..n {
                let val = lambda[i] + (target[i] - dot(&ar[i], &lambda)) / ar[i][i];
                let val = if i < ne { val } else { val.max(0.) };
                change = change.max((lambda[i] - val).abs());
                lambda[i] = val;
                peak = peak.max(val.abs())
            }
            if change <= 1e-13 * (1. + peak) {
                for (j, l) in rows.iter().zip(lambda) {
                    for (x, a) in result.iter_mut().zip(j) {
                        *x += a * l
                    }
                }
                return Ok((count, result));
            }
        }
        Err("contact PGS did not converge")
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Shape {
    Boxes {
        first: V,
        second: V,
        qa: Q,
    },
    Segments {
        ha: f64,
        hb: f64,
        qa: Q,
        exact: bool,
    },
    Hull {
        vertices: Vec<V>,
        other: Option<Vec<V>>,
        radius: f64,
    },
    Capsule {
        half: f64,
    },
    Cylinder {
        half: f64,
    },
    Box {
        extent: V,
    },
}
struct Hit {
    normal: V,
    point: V,
    gap: f64,
    tangent: Option<V>,
}
impl Pair {
    fn hits(&self, f: &Frames) -> R<Vec<Hit>> {
        let a = add(f.p[self.a], rot(f.q[self.a], self.pa));
        let b = add(f.p[self.b], rot(f.q[self.b], self.pb));
        let u = mul(f.q[self.b], self.orientation.unwrap_or(unit(0)));
        if let Some(Shape::Hull {
            ref vertices,
            other: Some(ref other),
            ..
        }) = self.shape
        {
            let delta = sub(b, a);
            if self.ra > 0.
                && self.rb > 0.
                && dot(&delta, &delta) > (self.ra + self.rb).powi(2)
                && vertices
                    .iter()
                    .all(|v| dot(v, v) <= self.rb * self.rb + 1e-14)
                && other.iter().all(|v| dot(v, v) <= self.ra * self.ra + 1e-14)
            {
                return Ok(vec![]);
            }
            let x: Vec<_> = other.iter().map(|&v| add(a, rot(f.q[self.a], v))).collect();
            let y: Vec<_> = vertices.iter().map(|&v| add(b, rot(u, v))).collect();
            return convex::collide(&x, &y);
        }
        let mut axis = rot(u, unit(2));
        let mut out = Vec::new();
        if let Some(Shape::Boxes { first, second, qa }) = self.shape {
            // engine_collision_driver.c box-box postfilter and mju_outsideBox.
            let qa = mul(f.q[self.a], qa);
            let mut contacts = boxes(a, b, qa, u, first, second);
            contacts.retain(|h| {
                let outside = |p: V, q: Q, e: V| {
                    let v = rot(conj(q), sub(h.point, p));
                    if (0..3).any(|i| v[i].abs() > e[i] * 1.01) {
                        1
                    } else if (0..3).all(|i| v[i].abs() < e[i] / 1.01) {
                        -1
                    } else {
                        0
                    }
                };
                outside(a, qa, first) + outside(b, u, second) <= 0
            });
            for i in (0..contacts.len()).rev() {
                if contacts[i + 1..]
                    .iter()
                    .any(|x| x.point == contacts[i].point)
                {
                    contacts.remove(i);
                }
            }
            return Ok(contacts);
        }
        if let Some(Shape::Segments { ha, hb, qa, exact }) = self.shape {
            // Closest points of two finite spine segments. Cylinders are
            // enclosed by capsules for rejection only, never for contact response.
            let x = rot(mul(f.q[self.a], qa), unit(2));
            let y = axis;
            let r = sub(b, a);
            let dx = dot(&r, &x);
            let dy = dot(&r, &y);
            let xy = dot(&x, &y);
            let det = 1. - xy * xy;
            let mut candidates = vec![];
            if det > 1e-14 {
                let s = (dx - xy * dy) / det;
                let t = xy * s - dy;
                if s.abs() <= ha && t.abs() <= hb {
                    candidates.push((s, t));
                }
            }
            for sign in [-1., 1.] {
                let s = sign * ha;
                let t = sign * hb;
                candidates.push((s, (xy * s - dy).clamp(-hb, hb)));
                candidates.push(((dx + xy * t).clamp(-ha, ha), t));
            }
            let mut best = f64::INFINITY;
            for (s, t) in candidates {
                let start = add(a, scale(x, s));
                let mut normal = sub(add(b, scale(y, t)), start);
                let gap = normalize(&mut normal) - self.ra - self.rb;
                if gap > 0. || gap > best + 1e-12 {
                    continue;
                }
                if !exact {
                    return Err("overlapping bounds require unsupported narrow phase");
                }
                if gap < best - 1e-12 {
                    out.clear();
                    best = gap
                }
                let point = add(start, scale(normal, self.ra + gap * 0.5));
                if out
                    .iter()
                    .any(|h: &Hit| dot(&sub(point, h.point), &sub(point, h.point)) < 1e-20)
                {
                    continue;
                }
                if dot(&normal, &normal) < 0.5 {
                    return Err("degenerate capsule contact");
                }
                out.push(Hit {
                    normal,
                    gap,
                    point,
                    tangent: None,
                });
            }
            return Ok(out);
        }
        if let Some(local) = self.normal {
            let normal = rot(f.q[self.a], local);
            let mut emit = |x: V, r: f64, tangent: Option<V>| {
                let gap = dot(&sub(x, a), &normal) - r;
                if gap <= 0. && out.len() < 4 {
                    out.push(Hit {
                        normal,
                        point: sub(x, scale(normal, r + gap * 0.5)),
                        gap,
                        tangent,
                    })
                }
            };
            match self.shape {
                Some(Shape::Boxes { .. } | Shape::Segments { .. }) => {
                    return Err("invalid plane contact")
                }
                None => emit(b, self.rb, None),
                Some(Shape::Hull {
                    ref vertices,
                    radius,
                    ..
                }) => {
                    let world: Vec<_> = vertices.iter().map(|&v| add(b, rot(u, v))).collect();
                    let first = *world
                        .iter()
                        .min_by(|x, y| dot(*x, &normal).total_cmp(&dot(*y, &normal)))
                        .unwrap();
                    let depth = dot(&normal, &sub(first, a));
                    let center = sub(first, scale(normal, depth * 0.5));
                    emit(first, 0., None);
                    for v in world
                        .into_iter()
                        .filter(|v| {
                            let r = sub(*v, center);
                            *v != first
                                && dot(&r, &r) >= (0.3 * radius).powi(2)
                                && dot(&normal, &sub(*v, a)) < 0.
                        })
                        .take(2)
                    {
                        emit(v, 0., None)
                    }
                }
                Some(Shape::Capsule { half }) => {
                    for sign in [1., -1.] {
                        emit(add(b, scale(axis, sign * half)), self.rb, Some(axis))
                    }
                }
                Some(Shape::Box { extent }) => {
                    for i in 0..8 {
                        let local: V = from_fn(|k| {
                            if i & (1 << k) == 0 {
                                -extent[k]
                            } else {
                                extent[k]
                            }
                        });
                        let mat = box_axes(u);
                        let corner: V = from_fn(|i| {
                            mat[0][i] * local[0] + mat[1][i] * local[1] + mat[2][i] * local[2]
                        });
                        if dot(&normal, &corner) <= 0. {
                            emit(add(b, corner), 0., None)
                        }
                    }
                }
                Some(Shape::Cylinder { half }) => {
                    if dot(&normal, &axis) > 0. {
                        axis = scale(axis, -1.)
                    }
                    let mut rim = sub(scale(axis, dot(&normal, &axis)), normal);
                    if normalize(&mut rim) < 1e-15 {
                        rim = rot(u, unit(0))
                    }
                    rim = scale(rim, self.rb);
                    let end = scale(axis, half);
                    emit(add(add(b, rim), end), 0., None);
                    emit(sub(add(b, rim), end), 0., None);
                    let mut side = cross(rim, end);
                    normalize(&mut side);
                    for sign in [1., -1.] {
                        emit(
                            add(
                                add(add(b, end), scale(rim, -0.5)),
                                scale(side, sign * self.rb * 3f64.sqrt() * 0.5),
                            ),
                            0.,
                            None,
                        )
                    }
                }
            }
        } else {
            let mut normal;
            let gap;
            if let Some(Shape::Box { extent }) = self.shape {
                let center = rot(conj(u), sub(a, b));
                let closest = from_fn(|i| center[i].clamp(-extent[i], extent[i]));
                normal = sub(closest, center);
                let mut dist = normalize(&mut normal);
                if dist <= 1e-15 {
                    let mut best = f64::INFINITY;
                    for i in 0..3 {
                        for sign in [-1., 1.] {
                            let d = (sign * extent[i] - center[i]).abs();
                            if d < best {
                                best = d;
                                normal = scale(unit(i), -sign)
                            }
                        }
                    }
                    dist = -best;
                }
                normal = rot(u, normal);
                gap = dist - self.ra;
            } else {
                let c = if let Some(Shape::Capsule { half }) = self.shape {
                    add(b, scale(axis, dot(&axis, &sub(a, b)).clamp(-half, half)))
                } else {
                    b
                };
                normal = sub(c, a);
                gap = normalize(&mut normal) - self.ra - self.rb;
            }
            if gap <= 0. {
                out.push(Hit {
                    normal,
                    gap,
                    point: add(a, scale(normal, self.ra + gap * 0.5)),
                    tangent: None,
                })
            }
        }
        Ok(out)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Rule {
    solref: [f64; 2],
    solimp: [f64; 5],
    kind: Kind,
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Kind {
    Limit {
        joint: usize,
        range: [f64; 2],
        margin: f64,
        weight: f64,
    },
    Joint {
        a: usize,
        b: Option<usize>,
        poly: [f64; 5],
        weight: f64,
    },
    Connect {
        a: usize,
        b: usize,
        pa: V,
        pb: V,
    },
    Weld {
        a: usize,
        b: usize,
        pa: V,
        pb: V,
        relative: Q,
        torque: f64,
        spin_weight: f64,
    },
}
fn params_ok([a, b, width, mid, p]: [f64; 5], r: [f64; 2]) -> bool {
    (0.0001..=0.9999).contains(&a)
        && (0.0001..=0.9999).contains(&b)
        && width >= 0.
        && mid > 0.
        && mid < 1.
        && p >= 1.
        && r[0] * r[1] >= 0.
}
fn gains(imp: [f64; 5], r: [f64; 2], dist: f64, dt: f64) -> (f64, f64, f64) {
    let d = impedance(imp, dist);
    let hi = imp[1];
    let [t, z] = r;
    let t = if t > 0. { t.max(2. * dt) } else { t };
    let k = if t > 0. {
        1. / (hi * hi * t * t * z * z).max(1e-15)
    } else {
        -t / (hi * hi)
    };
    let b = if z > 0. {
        2. / (hi * t).max(1e-15)
    } else {
        -z / hi
    };
    (k * d, b, (1. - d) / d)
}
impl Rule {
    pub(super) fn home(&mut self, m: &[f64], spin: &[f64]) {
        match &mut self.kind {
            Kind::Joint { a, b, weight, .. } => *weight = m[*a] + b.map_or(0., |j| m[j]),
            Kind::Weld {
                a, b, spin_weight, ..
            } => *spin_weight = spin[*a] + spin[*b],
            _ => (),
        }
    }
    pub(super) fn limit_joint(&self) -> Option<usize> {
        if let Kind::Limit { joint, .. } = self.kind {
            Some(joint)
        } else {
            None
        }
    }
    pub(super) fn set_weight(&mut self, x: f64) {
        if let Kind::Limit { ref mut weight, .. } = self.kind {
            *weight = x
        }
    }
    pub(super) fn packed_limit(&self) -> R<(usize, [f64; 2], f64, f64)> {
        if let Kind::Limit {
            joint,
            range,
            margin,
            weight,
        } = self.kind
        {
            if self.solref == [0.02, 1.] && self.solimp == [0.9, 0.95, 0.001, 0.5, 2.] {
                return Ok((joint, range, margin, weight));
            }
        }
        Err("packed rules require scalar limits and default impedance")
    }
    pub(super) fn validate(&self, m: &Spec) -> R<()> {
        let scalar = |i: usize| m.joints.get(i).is_some_and(|x| x.kind >= 2);
        let bodies = |a, b| a != b && a < m.bodies.len() && b < m.bodies.len();
        if !params_ok(self.solimp, self.solref)
            || !match self.kind {
                Kind::Limit {
                    joint,
                    range,
                    margin,
                    weight,
                } => scalar(joint) && range[0] < range[1] && margin >= 0. && weight > 0.,
                Kind::Joint { a, b, weight, .. } => {
                    scalar(a) && b.is_none_or(|j| j != a && scalar(j)) && weight > 0.
                }
                Kind::Connect { a, b, .. } => bodies(a, b),
                Kind::Weld {
                    a,
                    b,
                    relative,
                    torque,
                    spin_weight,
                    ..
                } => bodies(a, b) && valid_q(relative) && torque >= 0. && spin_weight >= 0.,
            }
        {
            return Err("invalid equality or limit");
        }
        Ok(())
    }
}
fn conj([w, x, y, z]: Q) -> Q {
    [w, -x, -y, -z]
}
impl Model {
    pub(super) fn angular(&self, f: &Frames, i: usize) -> Vec<V> {
        let mut out = vec![[0.; 3]; self.coords.nv];
        let mut k = self.last[i];
        while let Some(j) = k {
            out[j] = ang(f.d[j]);
            k = self.parent[j]
        }
        out
    }
    fn rules(
        &self,
        f: &Frames,
        q: &[f64],
        v: &[f64],
        rows: &mut Vec<Vec<f64>>,
        reg: &mut Vec<f64>,
        target: &mut Vec<f64>,
    ) -> usize {
        let n = v.len();
        let mut ne = 0;
        for limits in [false, true] {
            for rule in &self.m.rules {
                if matches!(rule.kind, Kind::Limit { .. }) != limits {
                    continue;
                }
                let mut push = |j: Vec<f64>, x: f64, dist: f64, weight: f64| {
                    let (k, b, r) = gains(rule.solimp, rule.solref, dist, self.m.dt);
                    target.push(-b * dot(&j, v) - k * x);
                    reg.push((r * weight).max(1e-15));
                    rows.push(j);
                };
                match rule.kind {
                    Kind::Limit {
                        joint,
                        range,
                        margin,
                        weight,
                    } => {
                        let (a, s, _, _) = self.coords.entries[joint];
                        for (side, bound) in [(-1., range[0]), (1., range[1])] {
                            let x = side * (bound - q[a]) - margin;
                            if x < 0. {
                                let mut j = vec![0.; n];
                                j[s] = -side;
                                push(j, x, x, weight)
                            }
                        }
                    }
                    Kind::Joint {
                        a,
                        b,
                        poly: [c0, c1, c2, c3, c4],
                        weight,
                    } => {
                        let (i, s, _, _) = self.coords.entries[a];
                        let mut j = vec![0.; n];
                        j[s] = 1.;
                        let mut x = q[i] - self.m.qpos0[i] - c0;
                        if let Some(b) = b {
                            let (k, t, _, _) = self.coords.entries[b];
                            let y = q[k] - self.m.qpos0[k];
                            x -= y * (c1 + y * (c2 + y * (c3 + y * c4)));
                            j[t] = -(c1 + y * (2. * c2 + y * (3. * c3 + y * 4. * c4)))
                        }
                        push(j, x, x, weight)
                    }
                    Kind::Connect { a, b, pa, pb } | Kind::Weld { a, b, pa, pb, .. } => {
                        let x = add(f.p[a], rot(f.q[a], pa));
                        let y = add(f.p[b], rot(f.q[b], pb));
                        let ja = self.jac(f, a, x);
                        let jb = self.jac(f, b, y);
                        let mut err = sub(x, y).to_vec();
                        let mut js: Vec<Vec<f64>> = (0..3)
                            .map(|l| (0..n).map(|i| ja[i][l] - jb[i][l]).collect())
                            .collect();
                        let mut weights =
                            vec![self.m.bodies[a].invweight + self.m.bodies[b].invweight; 3];
                        if let Kind::Weld {
                            relative,
                            torque,
                            spin_weight,
                            ..
                        } = rule.kind
                        {
                            let u = mul(f.q[a], relative);
                            let w = conj(f.q[b]);
                            let e = mul(w, u);
                            let ra = self.angular(f, a);
                            let rb = self.angular(f, b);
                            for l in 1..4 {
                                err.push(e[l] * torque);
                                weights.push(spin_weight);
                                js.push(
                                    (0..n)
                                        .map(|i| {
                                            let [x, y, z] = sub(ra[i], rb[i]);
                                            0.5 * torque * mul(mul(w, [0., x, y, z]), u)[l]
                                        })
                                        .collect(),
                                )
                            }
                        }
                        let norm = dot(&err, &err).sqrt();
                        for ((j, x), wt) in js.into_iter().zip(err).zip(weights) {
                            push(j, x, norm, wt)
                        }
                    }
                }
            }
            if !limits {
                ne = rows.len()
            }
        }
        ne
    }
}

// engine_collision_box.c mjc_BoxBox, zero margin. Equivalent world-frame
// projections and polygon clipping instead of permuting the face to +Z.
fn box_axes([w, x, y, z]: Q) -> [V; 3] {
    [
        [
            w * w + x * x - y * y - z * z,
            2. * (x * y + w * z),
            2. * (x * z - w * y),
        ],
        [
            2. * (x * y - w * z),
            w * w - x * x + y * y - z * z,
            2. * (y * z + w * x),
        ],
        [
            2. * (x * z + w * y),
            2. * (y * z - w * x),
            w * w - x * x - y * y + z * z,
        ],
    ]
}
fn boxes(a: V, b: V, qa: Q, qb: Q, ea: V, eb: V) -> Vec<Hit> {
    let delta = sub(b, a);
    let radius = dot(&ea, &ea).sqrt() + dot(&eb, &eb).sqrt();
    if dot(&delta, &delta) > radius * radius {
        return vec![];
    }
    let axes = box_axes;
    let x = axes(qa);
    let y = axes(qb);
    let project =
        |u: [V; 3], size: V, n: V| -> f64 { (0..3).map(|i| size[i] * dot(&u[i], &n).abs()).sum() };
    let mut depth = f64::INFINITY;
    let mut normal = [0.; 3];
    let mut code = 0;
    for i in 0..15 {
        let (n, d, overlap) = if i < 6 {
            let n = if i % 2 == 0 { x[i / 2] } else { y[i / 2] };
            let d = dot(&delta, &n);
            let overlap = if i % 2 == 0 {
                -d.abs() + ea[i / 2] + project(y, eb, n)
            } else {
                -d.abs() + eb[i / 2] + project(x, ea, n)
            };
            (n, d, overlap)
        } else {
            // mjc_BoxBox tests edge axes in the first box's frame. Avoid
            // subtracting nearly parallel world-space vectors.
            let j = (i - 6) / 3;
            let k = (i - 6) % 3;
            let rel: V = from_fn(|l| dot(&x[l], &y[k]));
            let mut axis = cross(unit(j), rel);
            let len = normalize(&mut axis);
            if len < 1e-15 {
                continue;
            }
            let diff: V = from_fn(|l| dot(&x[l], &delta));
            let d = dot(&diff, &axis);
            let mut width = 0.;
            for l in 0..3 {
                if l != j {
                    width += ea[l] * axis[l].abs()
                }
            }
            for l in 0..3 {
                if l != k {
                    width += eb[l] * dot(&x[j], &y[3 - l - k]).abs() / len
                }
            }
            let n = from_fn(|l| x[0][l] * axis[0] + x[1][l] * axis[1] + x[2][l] * axis[2]);
            (n, d, width - d.abs())
        };
        if overlap < 0. {
            return vec![];
        }
        if overlap < depth * if i < 6 { 1. } else { 1. - 1e-12 } {
            depth = overlap;
            normal = if d < 0. { scale(n, -1.) } else { n };
            code = i;
        }
    }
    let edge = code >= 6;
    let swap = !edge && code % 2 == 1;
    let (p, q, u, v, h, g, n) = if swap {
        (b, a, y, x, eb, ea, scale(normal, -1.))
    } else {
        (a, b, x, y, ea, eb, normal)
    };
    let align = |ax: [V; 3]| {
        (0..3)
            .max_by(|&i, &j| dot(&ax[i], &n).abs().total_cmp(&dot(&ax[j], &n).abs()))
            .unwrap()
    };
    let i = align(u);
    let j = align(v);
    let face = scale(u[i], dot(&u[i], &n).signum());
    let refpt = add(p, scale(face, h[i]));
    let center = sub(q, scale(v[j], g[j] * dot(&v[j], &n).signum()));
    let side = |k: usize| scale(v[k % 3], g[k % 3]);
    let r = side(j + 1);
    let t = side(j + 2);
    let mut poly = vec![
        add(add(center, r), t),
        add(sub(center, r), t),
        sub(sub(center, r), t),
        sub(add(center, r), t),
    ];
    let gap = |z: V| {
        if edge {
            dot(&sub(z, refpt), &face) / dot(&face, &n)
        } else {
            let mut d = dot(&sub(q, p), &face) - h[i];
            for k in 0..3 {
                d += dot(&v[k], &face) * dot(&sub(z, q), &v[k]).clamp(-g[k], g[k])
            }
            d
        }
    };
    if !edge {
        // Face clipping in reference coordinates, preserving the order of
        // operations in mjc_BoxBox (including the closest vertex).
        let sign = dot(&face, &u[i]).signum();
        let (l, r, ax, ay) = match i {
            0 => (2, 1, scale(u[2], -sign), u[1]),
            1 => (0, 2, u[0], scale(u[2], -sign)),
            _ => (0, 1, scale(u[0], sign), u[1]),
        };
        let bound = [h[l], h[r]];
        let local = |d: V| [dot(&ax, &d), dot(&ay, &d), dot(&face, &d)];
        let mut start = local(sub(q, p));
        start[2] -= h[i];
        let mut sides = vec![];
        for k in 0..3 {
            let axis = local(v[k]);
            let d = if axis[2] < 0. { g[k] } else { -g[k] };
            start = add(start, scale(axis, d));
            if axis[2].abs() < 0.5 {
                sides.push(scale(axis, -2. * d))
            }
        }
        let mut lines = vec![];
        let mut vertices = vec![start];
        let mut points = vec![];
        if !sides.is_empty() {
            lines.push((start, sides[0]));
            vertices.push(add(start, sides[0]));
        }
        if sides.len() == 2 {
            let (a, b) = (sides[0], sides[1]);
            lines.extend([(start, b), (add(start, a), b), (add(start, b), a)]);
            vertices.extend([add(start, b), add(add(start, a), b)]);
            let det = a[0] * b[1] - b[0] * a[1];
            if det.abs() > 1e-15 {
                for sx in [-1., 1.] {
                    for sy in [-1., 1.] {
                        let x = sx * bound[0];
                        let y = sy * bound[1];
                        let dx = x - start[0];
                        let dy = y - start[1];
                        let t = (dx * b[1] - dy * b[0]) / det;
                        let z = (dy * a[0] - dx * a[1]) / det;
                        if t > 0. && t < 1. && z > 0. && z < 1. {
                            points.push([x, y, start[2] + t * a[2] + z * b[2]])
                        }
                    }
                }
            }
        }
        for (base, dir) in lines {
            for k in 0..2 {
                if dir[k].abs() > 1e-15 {
                    for sign in [-1., 1.] {
                        let t = (sign * bound[k] - base[k]) * (1. / dir[k]);
                        if (0.0..=1.).contains(&t)
                            && (base[1 - k] + dir[1 - k] * t).abs() <= bound[1 - k]
                        {
                            points.push(add(base, scale(dir, t)))
                        }
                    }
                }
            }
        }
        for (idx, z) in vertices.into_iter().enumerate() {
            if idx == 0 || z[0].abs() < bound[0] && z[1].abs() < bound[1] {
                points.push(z)
            }
        }
        return points
            .into_iter()
            .filter(|z| z[2] <= 0.)
            .map(|z| {
                let gap = z[2] * 0.5;
                let point = add(
                    p,
                    add(
                        add(scale(ax, z[0]), scale(ay, z[1])),
                        scale(face, h[i] + gap),
                    ),
                );
                Hit {
                    normal,
                    point,
                    gap,
                    tangent: None,
                }
            })
            .collect();
    }
    for k in 0..3 {
        if k == i {
            continue;
        }
        for sign in [-1., 1.] {
            let plane = |z: V| sign * dot(&sub(sub(z, refpt), scale(n, gap(z))), &u[k]) - h[k];
            let Some(mut prev) = poly.last().copied() else {
                return vec![];
            };
            let mut next = vec![];
            for z in poly {
                let (d, e) = (plane(prev), plane(z));
                if (d < 0. && e > 0.) || (d > 0. && e < 0.) {
                    next.push(add(prev, scale(sub(z, prev), d / (d - e))));
                }
                if e <= 0. {
                    next.push(z)
                }
                prev = z;
            }
            poly = next;
        }
    }
    poly.into_iter()
        .filter_map(|z| {
            let d = gap(z);
            if d > 0. {
                return None;
            }
            Some(Hit {
                normal,
                point: sub(z, scale(n, 0.5 * d)),
                gap: if edge { d } else { d * 0.5 },
                tangent: None,
            })
        })
        .collect()
}
