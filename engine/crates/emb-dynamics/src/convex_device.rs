// One immutable geometry table per batch. Header offsets and edge indices are
// u64 words. Coordinates use IEEE binary64 bits, never native tuple layouts.
#[cfg(not(target_arch = "nvptx64"))]
pub(crate) fn pack(bodies: &[crate::contact::Body]) -> Vec<u64> {
    let mut table = vec![0; bodies.len()];
    for (index, body) in bodies.iter().enumerate() {
        let h = body.hull.as_deref().unwrap_or_else(|| cube());
        let simple = body.hull.is_none();
        table[index] = table.len() as u64;
        table.extend([
            h.points.len() as u64,
            h.planes.len() as u64,
            h.edges.len() as u64,
            h.directions.len() as u64,
            h.cylinder as u64,
            simple as u64,
        ]);
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for v in &h.points {
            for i in 0..3 {
                let x = if simple { v[i] * body.half[i] } else { v[i] };
                lo[i] = lo[i].min(x);
                hi[i] = hi[i].max(x);
                table.push(x.to_bits())
            }
        }
        for &(n, k) in &h.planes {
            table.extend(n.map(f64::to_bits));
            table.push(
                (if simple {
                    dot(body.half, n.map(f64::abs))
                } else {
                    k
                })
                .to_bits(),
            );
        }
        for &edge in &h.edges {
            table.extend(edge.map(|i| i as u64))
        }
        for &d in &h.directions {
            table.extend(d.map(f64::to_bits))
        }
        table.extend(mul(add(lo, hi), 0.5).map(f64::to_bits));
        table.extend(mul(sub(hi, lo), 0.5).map(f64::to_bits));
    }
    table
}
#[cfg(target_arch = "nvptx64")]
#[derive(Clone, Copy, Debug)]
pub struct Hull {
    ptr: *const u64,
    pub(crate) cylinder: bool,
    pub(crate) simple: bool,
}
#[cfg(target_arch = "nvptx64")]
impl Hull {
    // SAFETY: host pack() writes one header for each validated body. The
    // allocation is retained until every dispatch using this table finishes.
    pub(crate) unsafe fn read(table: *const u64, index: usize) -> Self {
        let ptr = table.add(*table.add(index) as usize);
        Self {
            ptr,
            cylinder: *ptr.add(4) != 0,
            simple: *ptr.add(5) != 0,
        }
    }
    fn size(&self, i: usize) -> usize {
        unsafe { *self.ptr.add(i) as usize }
    }
    fn points(&self) -> &[V] {
        unsafe { core::slice::from_raw_parts(self.ptr.add(6).cast(), self.size(0)) }
    }
    fn planes_start(&self) -> usize {
        6 + 3 * self.size(0)
    }
    fn edges_start(&self) -> usize {
        self.planes_start() + 4 * self.size(1)
    }
    fn dirs_start(&self) -> usize {
        self.edges_start() + 2 * self.size(2)
    }
    fn planes(&self) -> impl Iterator<Item = (V, f64)> + '_ {
        let rows: &[[f64; 4]] = unsafe {
            core::slice::from_raw_parts(self.ptr.add(self.planes_start()).cast(), self.size(1))
        };
        rows.iter().map(|v| ([v[0], v[1], v[2]], v[3]))
    }
    fn edges(&self) -> &[[usize; 2]] {
        unsafe {
            core::slice::from_raw_parts(self.ptr.add(self.edges_start()).cast(), self.size(2))
        }
    }
    fn dirs(&self) -> &[V] {
        unsafe { core::slice::from_raw_parts(self.ptr.add(self.dirs_start()).cast(), self.size(3)) }
    }
    pub(crate) fn bounds(&self, s: &Shape) -> (V, V) {
        let [center, half] = unsafe {
            *self
                .ptr
                .add(self.dirs_start() + 3 * self.size(3))
                .cast::<[V; 2]>()
        };
        (
            add(s.p, rotate(s.r, center)),
            ID.map(|d| dot(half, s.r.map(|e| dot(e, d).abs()))),
        )
    }
}
#[cfg(target_arch = "nvptx64")]
struct Poly<'a> {
    s: &'a Shape,
    h: &'a Hull,
}
#[cfg(target_arch = "nvptx64")]
impl<'a> Poly<'a> {
    fn new(s: &'a Shape) -> Option<Self> {
        Some(Self {
            s,
            h: s.hull.as_ref()?,
        })
    }
    fn point(&self, i: usize) -> V {
        add(self.s.p, rotate(self.s.r, self.h.points()[i]))
    }
    fn planes(&self) -> impl Iterator<Item = (V, f64)> + '_ {
        self.h.planes().map(|(v, k)| {
            let n = rotate(self.s.r, v);
            (n, k + dot(self.s.p, n))
        })
    }
    fn dirs(&self) -> impl Iterator<Item = V> + '_ {
        self.h.dirs().iter().map(|&v| rotate(self.s.r, v))
    }
    fn project(&self, n: V) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = -lo;
        // The 48-sided prism has antipodal vertices. Find the support
        // azimuth by binary search on one quadrant; evaluate both caps and
        // both neighbors in world coordinates, including ties at a seam.
        if self.h.cylinder {
            let x = dot(n, self.s.r[0]);
            let y = dot(n, self.s.r[1]);
            if x.abs() + y.abs() > 1e-10 {
                let points = self.h.points();
                let (mut l, mut r) = (0, 12);
                while l < r {
                    let k = (l + r) / 2;
                    let d = sub(points[2 * k + 2], points[2 * k]);
                    if x.abs() * d[0] + y.abs() * d[1] > 0. {
                        l = k + 1
                    } else {
                        r = k
                    }
                }
                let quadrant = if x < 0. { 24 - l } else { l };
                let az = if y < 0. { 48 - quadrant } else { quadrant };
                for j in [47, 48, 49] {
                    for z in 0..2 {
                        hi = hi.max(dot(self.point(2 * ((az + j) % 48) + z), n));
                        lo = lo.min(dot(self.point(2 * ((az + j + 24) % 48) + z), n));
                    }
                }
                return (lo, hi);
            }
        }
        for i in 0..self.h.points().len() {
            let t = dot(self.point(i), n);
            lo = lo.min(t);
            hi = hi.max(t)
        }
        (lo, hi)
    }
    fn edges(&self) -> &[[usize; 2]] {
        self.h.edges()
    }
}

// Cache the usual small contact polygon once. For a very large clipped
// polygon repeat the exact edge walk rather than dropping any vertices.
#[cfg(target_arch = "nvptx64")]
fn manifold(a: &Poly, b: &Poly, n: V, mid: f64, depth: f64) -> Vec<Hit> {
    const LIMIT: usize = 96;
    let mut projected = [[0.; 3]; LIMIT];
    let mut len = 0;
    let mut chosen: Vec<Hit> = Vec::new();
    for pass in 0..4 {
        let mut best = 1e-16;
        let mut pick = None;
        let mut choose = |p: V| {
            let mut dist = f64::INFINITY;
            for &(q, _, _) in chosen.iter() {
                let d = sub(q, p);
                dist = dist.min(dot(d, d))
            }
            if dist > best {
                best = dist;
                pick = Some(p)
            }
        };
        if pass == 0 || len > LIMIT {
            let mut visit = |x: V| {
                let p = add(x, mul(n, mid - dot(n, x)));
                if pass == 0 {
                    if len < LIMIT {
                        projected[len] = p
                    }
                    len += 1
                }
                choose(p)
            };
            a.clip_edges(b, &mut visit);
            b.clip_edges(a, &mut visit);
        } else {
            for &p in &projected[..len] {
                choose(p)
            }
        }
        if let Some(p) = pick {
            chosen.push((p, n, depth))
        } else {
            break;
        }
    }
    chosen
}
