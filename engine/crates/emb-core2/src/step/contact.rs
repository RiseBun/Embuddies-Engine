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
                    rows.push(j);
                }
            }
        }
        let mut result = vec![0.; v.len()];
        let n = rows.len();
        if n == 0 {
            return Ok((count, result));
        }
        if n > 1024 {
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
            let x: Vec<_> = other.iter().map(|&v| add(a, rot(f.q[self.a], v))).collect();
            let y: Vec<_> = vertices.iter().map(|&v| add(b, rot(u, v))).collect();
            return convex::collide(&x, &y);
        }
        let mut axis = rot(u, unit(2));
        let mut out = Vec::new();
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
                        let corner = rot(
                            u,
                            from_fn(|k| {
                                if i & (1 << k) == 0 {
                                    -extent[k]
                                } else {
                                    extent[k]
                                }
                            }),
                        );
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
    fn angular(&self, f: &Frames, i: usize) -> Vec<V> {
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
