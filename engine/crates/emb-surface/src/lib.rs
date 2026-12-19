//! Depth-aware loft and boolean solid kernel. XYZ, lengths in metres.
use std::{panic::catch_unwind, slice};
fn median(v: &mut [f64]) -> f64 {
    let n = v.len();
    v.select_nth_unstable_by(n / 2, f64::total_cmp);
    v[n / 2]
}
fn fit(points: &[f64], cal: &[f64], n: usize) -> Vec<f64> {
    let mut bins = vec![vec![]; n * n];
    for p in points.chunks_exact(3) {
        if !p.iter().all(|v| v.is_finite()) || p[2] <= 0.0 {
            continue;
        }
        let x = (cal[0] * p[0] / p[2] + cal[2] - cal[4] + 0.5) / cal[6];
        let y = (cal[1] * p[1] / p[2] + cal[3] - cal[5] + 0.5) / cal[7];
        if (0.0..1.0).contains(&x) && (0.0..1.0).contains(&y) {
            bins[(y * n as f64) as usize * n + (x * n as f64) as usize].push(p[2]);
        }
    }
    let mut z: Vec<_> = bins
        .iter_mut()
        .map(|v| if v.is_empty() { f64::NAN } else { median(v) })
        .collect();
    // Edge-preserving local fit. Never blend distant surfaces.
    for _ in 0..3 {
        let old = z.clone();
        for i in 0..n * n {
            let mut vals = Vec::new();
            for a in (i / n).saturating_sub(1)..=(i / n + 1).min(n - 1) {
                for b in (i % n).saturating_sub(1)..=(i % n + 1).min(n - 1) {
                    let v = old[a * n + b];
                    if v.is_finite() && (!old[i].is_finite() || (v - old[i]).abs() < 0.04 * v) {
                        vals.push(v)
                    }
                }
            }
            if vals.len() >= 3 {
                let m = median(&mut vals);
                z[i] = if old[i].is_finite() {
                    old[i] * 0.65 + m * 0.35
                } else {
                    m
                }
            }
        }
    }
    z
}
/// # Safety
/// pts has count*3 doubles, camera has 8 doubles, out has n*n writable doubles. Buffers must not alias.
#[no_mangle]
pub unsafe extern "C" fn emb_fit(
    pts: *const f64,
    count: usize,
    camera: *const f64,
    n: usize,
    out: *mut f64,
) -> i32 {
    if pts.is_null()
        || camera.is_null()
        || out.is_null()
        || count > 8_000_000
        || !(2..=192).contains(&n)
    {
        return -1;
    }
    catch_unwind(|| {
        let a = fit(
            slice::from_raw_parts(pts, 3 * count),
            slice::from_raw_parts(camera, 8),
            n,
        );
        slice::from_raw_parts_mut(out, n * n).copy_from_slice(&a);
        0
    })
    .unwrap_or(-2)
}
fn loft(mask: &[u8], z: &[f64], n: usize, d: usize, thick: f64, flags: u32) -> Vec<u8> {
    let mut valid: Vec<_> = z
        .iter()
        .zip(mask)
        .filter(|(p, m)| p.is_finite() && **m > 0)
        .map(|(p, _)| *p)
        .collect();
    let center = if valid.is_empty() {
        0.
    } else {
        median(&mut valid)
    };
    let mut out = vec![0u8; n * d * n];
    for row in 0..n {
        let line = &mask[row * n..(row + 1) * n];
        let Some(left) = line.iter().position(|m| *m != 0) else {
            continue;
        };
        let right = line.iter().rposition(|m| *m != 0).unwrap();
        for x in left..=right {
            let i = row * n + x;
            if mask[i] == 0 {
                continue;
            }
            let u = ((x - left) as f64 + 0.5) / (right - left + 1) as f64 * 2. - 1.;
            let taper = if flags & 1 != 0 {
                (1. - u * u).sqrt().max(0.28)
            } else {
                1.
            };
            let offset = if z[i].is_finite() {
                ((z[i] - center) / thick).clamp(-0.3, 0.3)
            } else {
                0.
            };
            let front = (0.5 - 0.42 * taper + offset * 0.75).clamp(0., 0.40);
            let back = (0.5 + 0.42 * taper + offset * 0.25).clamp(0.6, 1.);
            for y in 0..d {
                let t = (y as f64 + 0.5) / d as f64;
                // Subtract an open swept cavity, preserving walls and a supporting floor.
                let cavity =
                    flags & 2 != 0 && row * 5 < n * 4 && u.abs() < 0.68 && (t - 0.5).abs() < 0.24;
                if !cavity && t >= front && t <= back {
                    out[(x * d + y) * n + (n - 1 - row)] = 1;
                }
            }
        }
    }
    out
}
/// # Safety
/// mask and z have n*n values. out has n*d*n bytes, disjoint from inputs.
#[no_mangle]
pub unsafe extern "C" fn emb_loft(
    mask: *const u8,
    z: *const f64,
    n: usize,
    d: usize,
    thick: f64,
    flags: u32,
    out: *mut u8,
) -> i32 {
    if mask.is_null()
        || z.is_null()
        || out.is_null()
        || !(2..=192).contains(&n)
        || !(2..=64).contains(&d)
        || !thick.is_finite()
        || thick <= 0.
        || flags > 3
    {
        return -1;
    }
    catch_unwind(|| {
        let a = loft(
            slice::from_raw_parts(mask, n * n),
            slice::from_raw_parts(z, n * n),
            n,
            d,
            thick,
            flags,
        );
        slice::from_raw_parts_mut(out, n * d * n).copy_from_slice(&a);
        0
    })
    .unwrap_or(-2)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn robust() {
        let p = [0., 0., 1., 0., 0., 1., 0., 0., 30.];
        let z = fit(&p, &[1., 1., 0., 0., 0., 0., 2., 2.], 2);
        assert_eq!(z[0], 1.);
    }
    #[test]
    fn topology() {
        let mut mask = [1; 100];
        mask[55] = 0;
        let v = loft(&mask, &[1.; 100], 10, 10, 1., 0);
        for y in 0..10 {
            assert_eq!(v[(50 + y) * 10 + 4], 0)
        }
    }
    #[test]
    fn hollow() {
        let v = loft(&[1; 100], &[1.; 100], 10, 10, 1., 3);
        assert_eq!(v[559], 0);
        assert_eq!(v[550], 1);
    }
    #[test]
    fn depth() {
        let mut z = [1.; 100];
        let a = loft(&[1; 100], &z, 10, 20, 0.2, 0);
        z[17] += 0.05;
        assert_ne!(a, loft(&[1; 100], &z, 10, 20, 0.2, 0));
    }
}

fn pack(mut v: Vec<u8>, n: usize, d: usize, cap: usize) -> Option<Vec<u16>> {
    let id = |x, y, z| (x * d + y) * n + z;
    let mut boxes = Vec::new();
    for x in 0..n {
        for y in 0..d {
            for z in 0..n {
                if v[id(x, y, z)] == 0 {
                    continue;
                }
                if boxes.len() >= cap * 6 {
                    return None;
                }
                let mut ez = z + 1;
                while ez < n && v[id(x, y, ez)] != 0 {
                    ez += 1
                }
                let mut ey = y + 1;
                while ey < d && (z..ez).all(|k| v[id(x, ey, k)] != 0) {
                    ey += 1
                }
                let mut ex = x + 1;
                while ex < n && (y..ey).all(|j| (z..ez).all(|k| v[id(ex, j, k)] != 0)) {
                    ex += 1
                }
                for i in x..ex {
                    for j in y..ey {
                        v[id(i, j, z)..id(i, j, z) + ez - z].fill(0);
                    }
                }
                boxes.extend([x, y, z, ex, ey, ez].map(|q| q as u16));
            }
        }
    }
    Some(boxes)
}
/// # Safety
/// input contains n*d*n bytes, out holds cap*6 disjoint u16 values.
#[no_mangle]
pub unsafe extern "C" fn emb_pack(
    input: *const u8,
    n: usize,
    d: usize,
    cap: usize,
    out: *mut u16,
) -> i32 {
    if input.is_null()
        || out.is_null()
        || !(2..=192).contains(&n)
        || !(2..=64).contains(&d)
        || cap > 50000
    {
        return -1;
    }
    catch_unwind(
        || match pack(slice::from_raw_parts(input, n * d * n).to_vec(), n, d, cap) {
            None => -3,
            Some(v) => {
                slice::from_raw_parts_mut(out, v.len()).copy_from_slice(&v);
                (v.len() / 6) as i32
            }
        },
    )
    .unwrap_or(-2)
}
#[test]
fn round_trip() {
    let v = loft(&[1; 400], &[1.; 400], 20, 12, 0.2, 3);
    let mut check = vec![0; v.len()];
    for b in pack(v.clone(), 20, 12, 500).unwrap().chunks_exact(6) {
        for i in b[0]..b[3] {
            for j in b[1]..b[4] {
                for k in b[2]..b[5] {
                    check[((i * 12 + j) * 20 + k) as usize] += 1;
                }
            }
        }
    }
    assert_eq!(check, v);
}

/// Triangulate supported samples only. Never bridge a mask hole or a depth jump.
/// # Safety
/// z and mask are contiguous n*n arrays. indices provides 6*n*n disjoint u32 slots.
#[no_mangle]
pub unsafe extern "C" fn emb_patch(
    z: *const f64,
    mask: *const u8,
    n: usize,
    jump: f64,
    indices: *mut u32,
) -> i32 {
    if z.is_null()
        || mask.is_null()
        || indices.is_null()
        || !(2..=192).contains(&n)
        || !jump.is_finite()
        || jump <= 0.0
    {
        return -1;
    }
    let z = slice::from_raw_parts(z, n * n);
    let mask = slice::from_raw_parts(mask, n * n);
    let dest = slice::from_raw_parts_mut(indices, 6 * n * n);
    let mut count = 0;
    for y in 0..n - 1 {
        for x in 0..n - 1 {
            let k = y * n + x;
            let diag = if (z[k] - z[k + n + 1]).abs() < (z[k + 1] - z[k + n]).abs() {
                [[k, k + n, k + n + 1], [k, k + n + 1, k + 1]]
            } else {
                [[k, k + n, k + 1], [k + 1, k + n, k + n + 1]]
            };
            for ids in diag {
                if ids.iter().any(|&i| mask[i] == 0 || !z[i].is_finite()) {
                    continue;
                }
                if (0..3).any(|j| (z[ids[j]] - z[ids[(j + 1) % 3]]).abs() > jump) {
                    continue;
                }
                dest[count..count + 3].copy_from_slice(&ids.map(|v| v as u32));
                count += 3;
            }
        }
    }
    (count / 3) as i32
}
#[test]
fn occlusion() {
    let mut indices = [0u32; 54];
    let mut m = [1u8; 9];
    m[4] = 0;
    let z = [1., 1., 4., 1., 1., 4., 1., 1., 4.];
    let c = unsafe { emb_patch(z.as_ptr(), m.as_ptr(), 3, 0.1, indices.as_mut_ptr()) };
    assert!(c > 0);
    for &i in &indices[..3 * c as usize] {
        assert!(i != 4 && i % 3 != 2)
    }
}
mod refine;
mod sections;
mod vessel;
