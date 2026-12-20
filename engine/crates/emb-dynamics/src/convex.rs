//! Convex contact geometry. Planes point outwards and use local coordinates.
use super::{
    collision::{Hit, Shape},
    *,
};
#[cfg(not(target_arch = "nvptx64"))]
use std::collections::BTreeMap;
#[cfg(not(target_arch = "nvptx64"))]
use std::sync::{Arc, OnceLock};
#[cfg(not(target_arch = "nvptx64"))]
type Face = [usize; 3];
fn unit(d: V) -> Option<V> {
    let l = root64(dot(d, d));
    (l > 1e-12).then(|| mul(d, 1. / l))
}
#[cfg(not(target_arch = "nvptx64"))]
#[derive(Debug)]
pub struct Hull {
    local_bounds: (V, V),
    faces: Vec<Face>,
    lighting: OnceLock<Vec<f64>>,
    pub(crate) points: Vec<V>,
    pub(crate) planes: Vec<(V, f64)>,
    edges: Vec<[usize; 2]>,
    directions: Vec<V>,
    pub(crate) cylinder: bool,
}
#[cfg(not(target_arch = "nvptx64"))]
impl Hull {
    fn extents(points: &[V]) -> (V, V) {
        let mut lo = points[0];
        let mut hi = lo;
        for p in points {
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i])
            }
        }
        (mul(add(lo, hi), 0.5), mul(sub(hi, lo), 0.5))
    }
    pub(crate) fn bounds(&self, s: &Shape) -> (V, V) {
        let (center, half) = self.local_bounds;
        (
            add(s.p, rotate(s.r, center)),
            ID.map(|d| dot(half, s.r.map(|e| dot(e, d).abs()))),
        )
    }
    pub fn new(points: Vec<V>, faces: Vec<Face>) -> Result<Self, &'static str> {
        if !(4..=512).contains(&points.len())
            || !(4..=1020).contains(&faces.len())
            || !points.iter().flatten().all(|x| x.is_finite())
        {
            return Err("invalid hull or more than 512 vertices");
        }
        let mut planes: Vec<(V, f64)> = vec![];
        let mut adjacency = BTreeMap::new();
        for &[a, b, c] in &faces {
            if a.max(b).max(c) >= points.len() {
                return Err("bad hull indices");
            }
            let n = unit(cross(sub(points[b], points[a]), sub(points[c], points[a])))
                .ok_or("degenerate hull face")?;
            let h = dot(n, points[a]);
            if points.iter().any(|&p| dot(p, n) > h + 1e-8) {
                return Err("non-convex or inverted hull");
            }
            let plane = planes
                .iter()
                .position(|&(m, k)| dot(n, m) > 1. - 1e-12 && (h - k).abs() < 1e-9)
                .unwrap_or_else(|| {
                    planes.push((n, h));
                    planes.len() - 1
                });
            for (i, j) in [(a, b), (b, c), (c, a)] {
                if adjacency.insert((i, j), plane).is_some() {
                    return Err("non-manifold hull");
                }
            }
        }
        let mut edges = vec![];
        let mut directions: Vec<V> = vec![];
        for (&(i, j), k) in &adjacency {
            let other = adjacency.get(&(j, i)).ok_or("open hull")?;
            if i < j && other != k {
                edges.push([i, j]);
                let e = unit(sub(points[i], points[j])).ok_or("empty hull edge")?;
                if !directions.iter().any(|&d| dot(e, d).abs() > 1. - 1e-12) {
                    directions.push(e)
                }
            }
        }
        if planes.len() < 4 || directions.len() < 3 {
            return Err("hull lacks volume");
        }
        Ok(Self {
            faces,
            lighting: OnceLock::new(),
            local_bounds: Hull::extents(&points),
            points,
            planes,
            edges,
            directions,
            cylinder: false,
        })
    }
    pub fn cylinder(r: f64, h: f64) -> Result<Self, &'static str> {
        let mut points = vec![];
        let mut planes = vec![([0., 0., 1.], h), ([0., 0., -1.], h)];
        let mut edges = vec![];
        let mut directions = vec![ID[2]];
        const N: usize = 48;
        if !(r > 0. && h > 0. && r.is_finite() && h.is_finite()) {
            return Err("cylinder dimensions");
        }
        let theta = std::f64::consts::TAU / N as f64;
        for i in 0..N {
            let (s, c) = (theta * i as f64).sin_cos();
            points.extend([[r * c, r * s, -h], [r * c, r * s, h]]);
            let (s, c) = (theta * (i as f64 + 0.5)).sin_cos();
            planes.push(([c, s, 0.], r * (theta * 0.5).cos()));
            if i < N / 2 {
                directions.push([-s, c, 0.])
            }
            let a = i * 2;
            let b = (i + 1) % N * 2;
            edges.extend([[a, a + 1], [a, b], [a + 1, b + 1]]);
        }
        Ok(Self {
            faces: vec![],
            lighting: OnceLock::new(),
            local_bounds: Hull::extents(&points),
            points,
            planes,
            edges,
            directions,
            cylinder: true,
        })
    }
    /// Cached corner normals are generated only for shaded views. Weight by
    /// corner angle to avoid seams from coplanar fan triangulation. Do not
    /// blend across a crease steeper than 35 degrees.
    pub(crate) fn lighting(&self) -> &[f64] {
        self.lighting.get_or_init(|| {
            let mut incident = vec![Vec::new(); self.points.len()];
            let mut tris = Vec::new();
            for &ix in &self.faces {
                let p = ix.map(|i| self.points[i]);
                let u = sub(p[1], p[0]);
                let v = sub(p[2], p[0]);
                let area = cross(u, v);
                let len = dot(area, area).sqrt();
                let face = mul(area, 1. / len);
                for i in 0..3 {
                    let x = sub(p[(i + 1) % 3], p[i]);
                    let y = sub(p[(i + 2) % 3], p[i]);
                    incident[ix[i]].push((face, len.atan2(dot(x, y))));
                }
                tris.push((
                    ix,
                    face,
                    p[0],
                    mul(cross(v, face), 1. / len),
                    mul(cross(face, u), 1. / len),
                ));
            }
            let mut data = vec![];
            for (ix, face, a, u, v) in tris {
                let corners = ix.map(|i| {
                    let mut sum = [0.; 3];
                    for &(n, angle) in &incident[i] {
                        if dot(n, face) > 0.8191520442889918 {
                            sum = add(sum, mul(n, angle));
                        }
                    }
                    unit(sum).unwrap_or(face)
                });
                if corners.iter().any(|&n| dot(n, face) < 1. - 1e-12) {
                    for x in [face, a, u, v, corners[0], corners[1], corners[2]] {
                        data.extend(x);
                    }
                }
            }
            data
        })
    }
    pub fn shared(self) -> Arc<Self> {
        Arc::new(self)
    }
}
#[cfg(not(target_arch = "nvptx64"))]
fn cube() -> &'static Hull {
    static CUBE: OnceLock<Hull> = OnceLock::new();
    CUBE.get_or_init(|| {
        let mut points = vec![];
        let mut edges = vec![];
        let mut planes = vec![];
        for i in 0..8 {
            points.push(std::array::from_fn(|k| {
                if i & (1 << k) == 0 {
                    -1.
                } else {
                    1.
                }
            }));
            for j in [1, 2, 4] {
                if i & j == 0 {
                    edges.push([i, i + j])
                }
            }
        }
        for d in ID {
            planes.extend([(d, 1.), (mul(d, -1.), 1.)])
        }
        Hull {
            faces: vec![],
            lighting: OnceLock::new(),
            local_bounds: Hull::extents(&points),
            points,
            planes,
            edges,
            directions: ID.to_vec(),
            cylinder: false,
        }
    })
}
#[cfg(not(target_arch = "nvptx64"))]
struct Poly<'a> {
    vertices: Vec<V>,
    planes: Vec<(V, f64)>,
    edges: &'a [[usize; 2]],
    directions: Vec<V>,
}
#[cfg(not(target_arch = "nvptx64"))]
impl<'a> Poly<'a> {
    fn new(s: &'a Shape) -> Self {
        let h = s.hull.as_deref().unwrap_or_else(|| cube());
        let vertices = h
            .points
            .iter()
            .map(|&v| {
                let p = if s.hull.is_some() {
                    v
                } else {
                    std::array::from_fn(|k| v[k] * s.half[k])
                };
                add(s.p, rotate(s.r, p))
            })
            .collect();
        let planes = h
            .planes
            .iter()
            .map(|&(n, h)| {
                let k = if s.hull.is_some() {
                    h
                } else {
                    dot(s.half, n.map(f64::abs))
                };
                let n = rotate(s.r, n);
                (n, k + dot(s.p, n))
            })
            .collect();
        Self {
            vertices,
            planes,
            edges: &h.edges,
            directions: h.directions.iter().map(|&d| rotate(s.r, d)).collect(),
        }
    }
    fn project(&self, n: V) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = -lo;
        for &p in &self.vertices {
            let t = dot(p, n);
            lo = lo.min(t);
            hi = hi.max(t)
        }
        (lo, hi)
    }
    fn point(&self, i: usize) -> V {
        self.vertices[i]
    }
    fn planes(&self) -> impl Iterator<Item = (V, f64)> + '_ {
        self.planes.iter().copied()
    }
    fn dirs(&self) -> impl Iterator<Item = V> + '_ {
        self.directions.iter().copied()
    }
    fn edges(&self) -> &[[usize; 2]] {
        self.edges
    }
}
#[cfg(not(target_arch = "nvptx64"))]
impl Hull {
    fn points(&self) -> &[V] {
        &self.points
    }
    fn edges(&self) -> &[[usize; 2]] {
        &self.edges
    }
    fn planes(&self) -> impl Iterator<Item = (V, f64)> + '_ {
        self.planes.iter().copied()
    }
}
include!("convex_device.rs");
impl Poly<'_> {
    fn clip_edges(&self, other: &Poly, mut emit: impl FnMut(V)) {
        'edge: for &[i, j] in self.edges() {
            let a = self.point(i);
            let b = self.point(j);
            let d = sub(b, a);
            let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
            for (n, k) in other.planes() {
                let dist = k - dot(a, n);
                let rate = dot(d, n);
                if rate.abs() < 1e-13 {
                    if dist < -1e-10 {
                        continue 'edge;
                    }
                } else if rate > 0. {
                    hi = hi.min(dist / rate)
                } else {
                    lo = lo.max(dist / rate)
                }
                if lo > hi + 1e-10 {
                    continue 'edge;
                }
            }
            emit(add(a, mul(d, lo)));
            emit(add(a, mul(d, hi)))
        }
    }
}
#[cfg(not(target_arch = "nvptx64"))]
fn patch(points: Vec<V>, n: V, mid: f64, depth: f64) -> Vec<Hit> {
    let mut chosen: Vec<Hit> = vec![];
    // Project the overlap polygon on the midplane, keeping widely spaced constraints.
    let projected: Vec<_> = points
        .into_iter()
        .map(|p| add(p, mul(n, mid - dot(n, p))))
        .collect();
    for _ in 0..4 {
        let mut best = 1e-16;
        let mut candidate = None;
        for &p in &projected {
            let dist = chosen
                .iter()
                .map(|&(q, _, _)| {
                    let v = sub(q, p);
                    dot(v, v)
                })
                .fold(f64::INFINITY, f64::min);
            if dist > best {
                best = dist;
                candidate = Some(p)
            }
        }
        if let Some(p) = candidate {
            chosen.push((p, n, depth))
        } else {
            break;
        }
    }
    chosen
}
pub(super) fn collide(a: &Shape, b: &Shape) -> Vec<Hit> {
    if a.sphere {
        return sphere(a, b);
    }
    if b.sphere {
        return sphere(b, a)
            .into_iter()
            .map(|(p, n, h)| (p, mul(n, -1.), h))
            .collect();
    }
    if !a.complex() && b.hull.as_ref().is_some_and(|h| h.cylinder) {
        if let Some(hits) = cylinder_face(a, b) {
            return hits;
        }
    }
    if !b.complex() && a.hull.as_ref().is_some_and(|h| h.cylinder) {
        if let Some(hits) = cylinder_face(b, a) {
            return hits
                .into_iter()
                .map(|(p, n, h)| (p, mul(n, -1.), h))
                .collect();
        }
    }
    #[cfg(target_arch = "nvptx64")]
    if let (Some(x), Some(y)) = (&a.hull, &b.hull) {
        let (p, r) = x.bounds(a);
        let (q, t) = y.bounds(b);
        if (0..3).any(|i| (p[i] - q[i]).abs() > r[i] + t[i] + 1e-10) {
            return vec![];
        }
    }
    #[cfg(target_arch = "nvptx64")]
    let (Some(a), Some(b)) = (Poly::new(a), Poly::new(b)) else {
        return vec![];
    };
    #[cfg(not(target_arch = "nvptx64"))]
    let (a, b) = (Poly::new(a), Poly::new(b));
    let mut depth = f64::INFINITY;
    let mut normal = ID[0];
    let mut mid = 0.;
    let mut axis = |n: V| {
        let (la, ha) = a.project(n);
        let (lb, hb) = b.project(n);
        let left = ha - lb;
        let right = hb - la;
        if left < 0. || right < 0. {
            return false;
        }
        if left.min(right) + 1e-9 < depth {
            if left <= right {
                depth = left;
                normal = n;
                mid = 0.5 * (ha + lb)
            } else {
                depth = right;
                normal = mul(n, -1.);
                mid = -0.5 * (hb + la)
            }
        }
        true
    };
    for (n, _) in a.planes().chain(b.planes()) {
        if !axis(n) {
            return vec![];
        }
    }
    for u in a.dirs() {
        for v in b.dirs() {
            if let Some(n) = unit(cross(u, v)) {
                if !axis(n) {
                    return vec![];
                }
            }
        }
    }
    manifold(&a, &b, normal, mid, depth)
}
#[cfg(not(target_arch = "nvptx64"))]
fn manifold(a: &Poly, b: &Poly, normal: V, mid: f64, depth: f64) -> Vec<Hit> {
    let mut points = vec![];
    a.clip_edges(b, |p| points.push(p));
    b.clip_edges(a, |p| points.push(p));
    patch(points, normal, mid, depth)
}

// Support-plane conservative advancement of a sphere against a convex solid.
// Use the same exact closest-feature test as the discrete manifold.
fn cast_ball(ball: &Shape, solid: &Shape, u: V) -> Option<f64> {
    let mut t = 0.;
    for _ in 0..32 {
        let (normal, dist) = closest_solid(add(ball.p, mul(u, t)), solid)?;
        let gap = dist - ball.half[0];
        if gap <= 0. || (t > 0. && gap < 1e-13) {
            return (t > 0.).then_some(t);
        }
        let closing = -dot(normal, u);
        if closing <= 0. {
            return None;
        }
        t += gap / closing;
        if t >= 1. {
            return None;
        }
    }
    None
}

// Clip the common interval of overlap on every face normal and edge
// cross product. The discrete solver constructs the patch at entry.
pub(super) fn cast(a: &Shape, b: &Shape, u: V) -> Option<f64> {
    if a.sphere {
        return cast_ball(a, b, u);
    }
    if b.sphere {
        return cast_ball(b, a, mul(u, -1.));
    }
    #[cfg(target_arch = "nvptx64")]
    let (a, b) = (Poly::new(a)?, Poly::new(b)?);
    #[cfg(not(target_arch = "nvptx64"))]
    let (a, b) = (Poly::new(a), Poly::new(b));
    let mut lo = 0f64;
    let mut hi = 1f64;
    let mut clip = |n: V| {
        let (la, ha) = a.project(n);
        let (lb, hb) = b.project(n);
        let speed = dot(n, u);
        if speed == 0. {
            return la <= hb && lb <= ha;
        }
        let enter = (lb - ha) / speed;
        let exit = (hb - la) / speed;
        lo = lo.max(enter.min(exit));
        hi = hi.min(enter.max(exit));
        lo < hi
    };
    for (n, _) in a.planes().chain(b.planes()) {
        if !clip(n) {
            return None;
        }
    }
    for x in a.dirs() {
        for y in b.dirs() {
            if let Some(n) = unit(cross(x, y)) {
                if !clip(n) {
                    return None;
                }
            }
        }
    }
    (lo > 0.).then_some(lo)
}

fn closest_solid(center: V, solid: &Shape) -> Option<(V, f64)> {
    let h = solid.hull.as_ref()?;
    let p = solid.r.map(|e| dot(e, sub(center, solid.p)));
    let (outward, dist) = if h.cylinder {
        let radial = crate::contact::tangent_norm(p[0], p[1]);
        let dr = radial - solid.half[0];
        let dz = p[2].abs() - solid.half[2];
        let u = if radial > 1e-14 {
            [p[0] / radial, p[1] / radial, 0.]
        } else {
            ID[0]
        };
        let v = mul(ID[2], p[2].signum());
        if dr > 0. && dz > 0. {
            let l = crate::contact::tangent_norm(dr, dz);
            (add(mul(u, dr / l), mul(v, dz / l)), l)
        } else if dr > dz {
            (u, dr)
        } else {
            (v, dz)
        }
    } else {
        let mut dist = f64::NEG_INFINITY;
        let mut normal = ID[0];
        for (n, k) in h.planes() {
            let gap = dot(p, n) - k;
            if gap > dist {
                dist = gap;
                normal = n
            }
        }
        if dist <= 0. {
            (normal, dist)
        } else {
            let mut best = f64::INFINITY;
            let mut delta = [0.; 3];
            let mut candidate = |q: V| {
                let d = sub(p, q);
                let t = dot(d, d);
                if t < best {
                    delta = d;
                    best = t
                }
            };
            for (n, k) in h.planes() {
                let gap = dot(p, n) - k;
                if gap < 0. {
                    continue;
                }
                let q = sub(p, mul(n, gap));
                if h.planes().all(|(m, t)| dot(q, m) <= t + 1e-10) {
                    candidate(q)
                }
            }
            for &[i, j] in h.edges() {
                let a = h.points()[i];
                let d = sub(h.points()[j], a);
                candidate(add(
                    a,
                    mul(d, (dot(sub(p, a), d) / dot(d, d)).max(0.).min(1.)),
                ))
            }
            (unit(delta).unwrap_or(normal), root64(best))
        }
    };
    Some((rotate(solid.r, outward), dist))
}
fn sphere(ball: &Shape, solid: &Shape) -> Vec<Hit> {
    let Some((outward, dist)) = closest_solid(ball.p, solid) else {
        return vec![];
    };
    let depth = ball.half[0] - dist;
    if depth < 0. {
        return vec![];
    }
    let n = mul(outward, -1.);
    vec![(add(ball.p, mul(n, ball.half[0] - 0.5 * depth)), n, depth)]
}

// Exact support against a box face when the whole rim projects inside it.
// Side contacts constrain the two ends of the generator, avoiding polygon wobble.
fn cylinder_face(box_shape: &Shape, cyl: &Shape) -> Option<Vec<Hit>> {
    let axis = cyl.r[2];
    let radius = cyl.half[0];
    let half = cyl.half[2];
    let offset = sub(cyl.p, box_shape.p);
    let mut best = f64::INFINITY;
    let mut index = 0;
    let mut contained = [false; 3];
    for (i, &e) in box_shape.r.iter().enumerate() {
        let c = dot(axis, e).abs().min(1.);
        let extent = half * c + radius * root64(1. - c * c);
        let distance = dot(offset, e).abs();
        contained[i] = extent + distance <= box_shape.half[i] + 1e-12;
        let depth = box_shape.half[i] + extent - distance;
        if depth < 0. {
            return Some(vec![]);
        }
        if depth < best {
            best = depth;
            index = i
        }
    }
    if (0..3).any(|i| i != index && !contained[i]) {
        return None;
    }
    let e = box_shape.r[index];
    let n = mul(e, dot(offset, e).signum());
    let c = dot(n, axis);
    let radial = sub(n, mul(axis, c));
    let u = if dot(radial, radial) > 1e-16 {
        unit(radial)?
    } else {
        cyl.r[0]
    };
    let v = cross(axis, u);
    let mut points = vec![];
    for sign in [-1., 1.] {
        let center = add(cyl.p, mul(axis, sign * half));
        for dir in [mul(u, -1.), u, v, mul(v, -1.)] {
            let p = add(center, mul(dir, radius));
            let d = box_shape.half[index] - dot(n, sub(p, box_shape.p));
            if d >= 0. {
                points.push((add(p, mul(n, d * 0.5)), n, d))
            }
        }
    }
    Some(points)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cylinder(p: V) -> Shape {
        Shape {
            p,
            r: ID,
            half: [1., 1., 1.],
            sphere: false,
            hull: Some(Hull::cylinder(1., 1.).unwrap().shared()),
        }
    }
    #[test]
    fn cylinder_clearance_and_symmetry() {
        let a = cylinder([0.; 3]);
        let mut b = cylinder([1.5, 1.5, 0.]);
        assert!(collide(&a, &b).is_empty());
        b.p = [1.7, 0.12, 0.];
        let ab = collide(&a, &b);
        let ba = collide(&b, &a);
        assert!(!ab.is_empty() && ab.len() <= 4);
        assert!((ab[0].2 - ba[0].2).abs() < 1e-10);
        assert!(dot(ab[0].1, ba[0].1) < -0.99999);
    }
    #[test]
    fn hull_requires_closed_surface() {
        let points = vec![[0.; 3], ID[0], ID[1], ID[2]];
        let valid = vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        assert!(Hull::new(points.clone(), valid.clone()).is_ok());
        let mut bad = valid;
        bad[1] = bad[0];
        assert!(Hull::new(points, bad).is_err())
    }
}
