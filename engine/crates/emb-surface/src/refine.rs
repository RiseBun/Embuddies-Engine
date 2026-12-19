//! Shared boundary extraction, bounded Taubin filtering and path sweeping.
use std::collections::HashMap;
use std::slice;
type Pt = [f64; 3];
fn unit(v: Pt) -> Pt {
    let s = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    v.map(|x| x / s)
}
fn cross(a: Pt, b: Pt) -> Pt {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(v: Pt) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}
fn diff(a: Pt, b: Pt) -> Pt {
    std::array::from_fn(|j| a[j] - b[j])
}
fn smooth(x: &mut [Pt], faces: &[[u32; 3]], limit: f64) {
    let mut adj = vec![Vec::new(); x.len()];
    for t in faces {
        for j in 0..3 {
            let a = t[j] as usize;
            let b = t[(j + 1) % 3] as usize;
            adj[a].push(b);
            adj[b].push(a)
        }
    }
    for v in &mut adj {
        v.sort_unstable();
        v.dedup();
    }
    let start = x.to_vec();
    for _ in 0..4 {
        for alpha in [0.48, -0.50] {
            let prev = x.to_vec();
            for (i, nb) in adj.iter().enumerate() {
                if nb.is_empty() {
                    continue;
                }
                let p = std::array::from_fn(|j| {
                    prev[i][j]
                        + alpha
                            * (nb.iter().map(|&b| prev[b][j]).sum::<f64>() / nb.len() as f64
                                - prev[i][j])
                });
                let delta = diff(p, start[i]);
                let k = (limit / norm(delta).max(1e-12)).min(1.0);
                x[i] = std::array::from_fn(|j| start[i][j] + delta[j] * k);
            }
        }
    }
}
/// # Safety
/// grid holds nx*ny*nz bytes. vertices and faces each hold cap triples without aliasing.
/// sizes stores two counts, spacing holds three doubles.
#[no_mangle]
pub unsafe extern "C" fn emb_boundary(
    grid: *const u8,
    nx: usize,
    ny: usize,
    nz: usize,
    spacing: *const f64,
    cap: usize,
    vertices: *mut Pt,
    faces: *mut [u32; 3],
    sizes: *mut usize,
) -> i32 {
    if [nx, ny, nz].iter().any(|&x| x < 1 || x > 192)
        || cap > 1000000
        || grid.is_null()
        || vertices.is_null()
        || faces.is_null()
        || sizes.is_null()
        || spacing.is_null()
    {
        return -1;
    }
    let vox = slice::from_raw_parts(grid, nx * ny * nz);
    let step = slice::from_raw_parts(spacing, 3);
    let occ = |p: [i32; 3]| {
        p.iter()
            .zip([nx, ny, nz])
            .all(|(&v, n)| v >= 0 && (v as usize) < n)
            && vox[(p[0] as usize * ny + p[1] as usize) * nz + p[2] as usize] != 0
    };
    let mut ids = HashMap::new();
    let mut xyz = Vec::new();
    let mut tri = Vec::new();
    for idx in 0..vox.len() {
        if vox[idx] == 0 {
            continue;
        }
        let a = [
            (idx / (ny * nz)) as i32,
            ((idx / nz) % ny) as i32,
            (idx % nz) as i32,
        ];
        for axis in 0..3 {
            for s in [-1, 1] {
                let mut neighbor = a;
                neighbor[axis] += s;
                if occ(neighbor) {
                    continue;
                }
                let mut q = [0; 4];
                for (k, (du, dv)) in [(0, 0), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
                    let mut p = a;
                    p[axis] += (s + 1) / 2;
                    p[(axis + 1) % 3] += du;
                    p[(axis + 2) % 3] += dv;
                    q[k] = *ids.entry(p).or_insert_with(|| {
                        xyz.push(std::array::from_fn(|j| p[j] as f64 * step[j]));
                        xyz.len() as u32 - 1
                    });
                }
                if s < 0 {
                    q.swap(1, 3)
                }
                tri.push([q[0], q[1], q[2]]);
                tri.push([q[0], q[2], q[3]]);
                if xyz.len() > cap || tri.len() > cap {
                    return -2;
                }
            }
        }
    }
    smooth(
        &mut xyz,
        &tri,
        step.iter().copied().fold(f64::INFINITY, f64::min) * 0.46,
    );
    std::ptr::copy_nonoverlapping(xyz.as_ptr(), vertices, xyz.len());
    std::ptr::copy_nonoverlapping(tri.as_ptr(), faces, tri.len());
    *sizes = xyz.len();
    *sizes.add(1) = tri.len();
    0
}
/// # Safety
/// points contains count triples, output holds count*sides disjoint triples.
#[no_mangle]
pub unsafe extern "C" fn emb_sweep(
    points: *const Pt,
    count: usize,
    r: f64,
    sides: usize,
    out: *mut Pt,
) -> i32 {
    if count < 2
        || count > 10000
        || !(3..=128).contains(&sides)
        || !r.is_finite()
        || r <= 0.0
        || out.is_null()
        || points.is_null()
    {
        return -1;
    }
    let pts = slice::from_raw_parts(points, count);
    let dest = slice::from_raw_parts_mut(out, count * sides);
    let mut u = [0., 0., 1.];
    for i in 0..count {
        let t = unit(diff(pts[(i + 1).min(count - 1)], pts[i.saturating_sub(1)]));
        if norm(t) < 0.5 {
            return -2;
        }
        if norm(cross(t, u)) < 0.001 {
            u = if t[0].abs() < 0.8 {
                [1., 0., 0.]
            } else {
                [0., 1., 0.]
            };
        }
        let v = unit(cross(t, u));
        u = unit(cross(v, t));
        for j in 0..sides {
            let (sn, cs) = (std::f64::consts::TAU * j as f64 / sides as f64).sin_cos();
            dest[i * sides + j] = std::array::from_fn(|k| pts[i][k] + r * (cs * u[k] + sn * v[k]));
        }
    }
    0
}
#[test]
fn seam() {
    let mut n = [0; 2];
    unsafe {
        assert_eq!(
            emb_boundary(
                [1, 1].as_ptr(),
                2,
                1,
                1,
                [1.; 3].as_ptr(),
                32,
                [[0.; 3]; 32].as_mut_ptr(),
                [[0; 3]; 32].as_mut_ptr(),
                n.as_mut_ptr()
            ),
            0
        )
    }
    assert_eq!(n, [12, 20]);
}
#[test]
fn tube() {
    let a = [[0., 0., 0.], [0., 0., 2.], [1., 0., 3.]];
    let mut p = [[0.; 3]; 24];
    unsafe { assert_eq!(emb_sweep(a.as_ptr(), 3, 0.3, 8, p.as_mut_ptr()), 0) }
    for i in 0..24 {
        assert!((norm(diff(p[i], a[i / 8])) - 0.3).abs() < 1e-10)
    }
}
