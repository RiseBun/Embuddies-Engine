// The upper triangle of the candidate matrix is stored as one small
// bitset per shape. Enumerating it in index order keeps the impulse solver
// deterministic even when two intervals exchange order between steps.
const WORDS: usize = MAX_COLLIDERS / 64;
const SWEEP_AT: usize = 13;
#[derive(Clone, Copy, Default)]
struct Proxy {
    low: V,
    high: V,
    mobile: bool,
    order: usize,
    next_mobile: usize,
    bits: [u64; WORDS],
}
fn broadphase(shapes: &[Shape], bodies: &[Body], mounts: &[Mount], buf: &mut SceneList<Proxy>) {
    let count = shapes.len();
    if count < SWEEP_AT {
        return;
    }
    let reuse = buf.len() == count;
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for (i, s) in shapes.iter().enumerate() {
        let b = &bodies[mounts[i].owner];
        if reuse && !buf[i].mobile {
            buf[i].bits = [0; WORDS];
            for k in 0..3 {
                let mid = (buf[i].high[k] + buf[i].low[k]) * 0.5;
                lo[k] = lo[k].min(mid);
                hi[k] = hi[k].max(mid);
            }
            continue;
        }
        let (p, r) = s.bounds();
        let pad = r.map(|a| a + 1e-10);
        let item = Proxy {
            low: sub(p, pad),
            high: add(p, pad),
            mobile: b.mass > 0. || b.link.is_some(),
            order: if reuse { buf[i].order } else { i },
            ..Proxy::default()
        };
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k])
        }
        if reuse {
            buf[i] = item
        } else {
            buf.push(item)
        }
    }
    let span = sub(hi, lo);
    let mut axis = 0;
    for k in 1..3 {
        if span[k] > span[axis] {
            axis = k
        }
    }
    // Shell sort the index column only. A persistent ordering amortizes
    // repeated sweeps in a multi-tick dispatch.
    let mut gap = if reuse { 1 } else { (count / 2).max(1) };
    while gap != 0 {
        for i in gap..count {
            let idx = buf[i].order;
            let value = buf[idx].low[axis];
            let mut j = i;
            while j >= gap && buf[buf[j - gap].order].low[axis] > value {
                buf[j].order = buf[j - gap].order;
                j -= gap;
            }
            buf[j].order = idx;
        }
        gap /= 2;
    }
    let mut next = count;
    for k in (0..count).rev() {
        buf[k].next_mobile = next;
        if buf[buf[k].order].mobile {
            next = k
        }
    }
    for k in 0..count {
        let a = buf[k].order;
        let mobile = buf[a].mobile;
        let mut j = if mobile { k + 1 } else { buf[k].next_mobile };
        while j < count {
            let b = buf[j].order;
            if buf[b].low[axis] > buf[a].high[axis] {
                break;
            }
            if mounts[a].owner != mounts[b].owner
                && (0..3)
                    .all(|d| buf[a].low[d] <= buf[b].high[d] && buf[b].low[d] <= buf[a].high[d])
            {
                let l = a.min(b);
                let r = a.max(b);
                buf[l].bits[r / 64] |= 1u64 << (r % 64);
            }
            j = if mobile { j + 1 } else { buf[j].next_mobile };
        }
    }
}
struct Candidates<'a> {
    row: Option<&'a Proxy>,
    next: usize,
    end: usize,
    word: usize,
    mask: u64,
}
impl<'a> Candidates<'a> {
    fn new(buf: &'a [Proxy], i: usize, count: usize) -> Self {
        Self {
            row: buf.get(i),
            next: i + 1,
            end: count,
            word: i / 64,
            mask: 0,
        }
    }
}
impl Iterator for Candidates<'_> {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let Some(row) = self.row else {
            if self.next >= self.end {
                return None;
            }
            self.next += 1;
            return Some(self.next - 1);
        };
        while self.mask == 0 {
            if self.word * 64 >= self.end {
                return None;
            }
            self.mask = row.bits[self.word];
            self.word += 1;
        }
        let b = self.mask.trailing_zeros() as usize;
        self.mask &= self.mask - 1;
        Some((self.word - 1) * 64 + b)
    }
}

#[cfg(all(test, not(target_arch = "nvptx64")))]
mod broadphase_tests {
    use super::*;
    #[test]
    fn workspace_stride() {
        for n in [0, 3, 12] {
            for count in [0, 1, 32, 50, 512] {
                assert_eq!(
                    scratch_bytes(n, width(n, count)),
                    Some(96 * 1024 + (704 + 31 * 8) * count)
                );
                assert_eq!(scratch_bytes(n, width(n, count) + 1), None);
            }
            assert_eq!(scratch_bytes(n, width(n, 513)), None);
            assert_eq!(scratch_bytes(n, 0), None);
        }
    }
    #[test]
    fn sweep_matches_full_scan_after_motion() {
        let mut bodies = Vec::new();
        let mut mounts = Vec::new();
        for i in 0..512 {
            let a = (i as f64) * 0.171;
            bodies.push(Body {
                link: None,
                sphere: i % 5 == 0,
                hull: None,
                inertial: None,
                half: [0.033; 3],
                mass: if i % 3 == 0 { 0. } else { 1. },
                friction: 0.7,
                p: [0.; 3],
                quat: [a.cos(), 0., 0., a.sin()],
                v: [0.; 3],
                w: [0.; 3],
            });
            mounts.push(Mount {
                owner: i,
                part: i,
                contype: 1,
                conaffinity: 1,
                exclusion_mask: 0,
                normal_only: false,
                exclude_link: None,
                offset: [0.; 3],
                quat: [1., 0., 0., 0.],
            });
        }
        let mut buf = vec![];
        let mut shapes = vec![];
        for t in 0..3 {
            for (i, b) in bodies.iter_mut().enumerate() {
                if t > 0 && b.mass == 0. {
                    continue;
                }
                let a = (i * 19 + t * 17) as f64;
                b.p = [
                    a.sin() * if t == 1 { 0.1 } else { 1. },
                    (a * 0.7).cos() * if t == 1 { 1. } else { 0.1 },
                    (a * 0.3).sin() * 0.08,
                ];
            }
            place(&bodies, &mounts, &[], &mut shapes);
            broadphase(&shapes, &bodies, &mounts, &mut buf);
            let mut hits_found = 0;
            for i in 0..512 {
                let relevant = |j: usize| {
                    (bodies[i].mass > 0. || bodies[j].mass > 0.)
                        && !hits(&shapes[i], &shapes[j]).is_empty()
                };
                let want: Vec<_> = (i + 1..512).filter(|&j| relevant(j)).collect();
                let got: Vec<_> = Candidates::new(&buf, i, 512)
                    .filter(|&j| relevant(j))
                    .collect();
                assert_eq!(got, want);
                hits_found += got.len();
            }
            assert!(hits_found > 100);
        }
    }
}
