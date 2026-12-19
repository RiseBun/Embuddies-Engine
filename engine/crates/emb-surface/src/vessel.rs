//! Z-up metre-space bridge for lathed vessels. One edit generates both meshes and contact primitives.
use std::f64::consts::{PI, TAU};
fn generate(profile: &[f64], p: &[f64], out: &mut [f64]) -> Result<usize, i32> {
    let radius = p[0];
    let h = p[1];
    let width = p[2];
    let tube = p[3];
    if !p.iter().all(|x| x.is_finite())
        || !(0.01..0.25).contains(&radius)
        || !(0.03..0.4).contains(&h)
        || width < 3. * tube
        || width > 0.2
        || tube <= 0.
        || tube > h * 0.10
    {
        return Err(-2);
    }
    let rows: Vec<_> = profile.chunks_exact(2).collect();
    if rows.len() < 6
        || rows
            .iter()
            .any(|a| !a[0].is_finite() || !a[1].is_finite() || a[0] <= 0.)
    {
        return Err(-3);
    }
    let max = rows.iter().map(|a| a[0]).fold(0., f64::max);
    let high = rows.iter().map(|a| a[1]).fold(0., f64::max);
    if high <= 0. {
        return Err(-3);
    }
    let section: Vec<(f64, f64)> = rows
        .iter()
        .map(|a| (radius * a[0] / max, h * a[1] / high))
        .collect();
    let base = section.last().unwrap().1;
    if base <= 0. || base >= h * 0.25 {
        return Err(-4);
    }
    let range = |z: f64| {
        let mut lo = radius;
        let mut hi: f64 = 0.;
        for w in section.windows(2) {
            let ((a, y), (b, t)) = (w[0], w[1]);
            if (z - y) * (z - t) <= 0. && (y - t).abs() > 1e-9 {
                let r = a + (z - y) * (b - a) / (t - y);
                lo = lo.min(r);
                hi = hi.max(r)
            }
        }
        (lo, hi)
    };
    let mut cursor = 0;
    let mut emit = |v: &[f64]| -> Result<(), i32> {
        if cursor + v.len() > out.len() {
            return Err(-5);
        }
        out[cursor..cursor + v.len()].copy_from_slice(v);
        cursor += v.len();
        Ok(())
    };
    let foot = range(base * 1.1).1;
    emit(&[foot, base])?;
    for &(r, z) in &section {
        for j in 0..64 {
            let a = TAU * j as f64 / 64.;
            emit(&[r * a.cos(), r * a.sin(), z])?
        }
    }
    // Tangential boxes around the open cavity, preserving wall taper.
    for k in 0..3 {
        let dz = (h - base) / 3.;
        let z = base + dz * (k as f64 + 0.5);
        let (ri, ro) = range(z);
        if ro <= ri {
            return Err(-6);
        }
        let slope = (range(z + dz * 0.35).1 - range(z - dz * 0.35).1) / (dz * 0.7);
        let mid = (ri + ro) / 2.;
        for j in 0..24 {
            let a = TAU * j as f64 / 24.;
            emit(&[
                mid * a.cos(),
                mid * a.sin(),
                z,
                (ro - ri) / 2.,
                (ro + slope.abs() * dz / 2.) * (PI / 24.).tan(),
                dz * 0.5 * slope.hypot(1.),
                a,
                slope.atan(),
            ])?
        }
    }
    for j in 0..=16 {
        let a = PI * j as f64 / 16.;
        let z = h * (0.53 + 0.28 * a.cos());
        let r = range(z).1 + width * a.sin() - tube * 0.25;
        emit(&[r, 0., z])?;
        for k in 0..12 {
            let b = TAU * k as f64 / 12.;
            let normal = (h * 0.28 * a.sin()).atan2(width * a.cos());
            emit(&[
                r + tube * b.cos() * normal.sin(),
                tube * b.sin(),
                z + tube * b.cos() * normal.cos(),
            ])?;
        }
    }
    Ok(cursor)
}
/// # Safety
/// Caller supplies 2*n doubles, four dimensions, and a separate output of cap doubles.
#[no_mangle]
pub unsafe extern "C" fn emb_vessel(
    section: *const f64,
    n: usize,
    params: *const f64,
    out: *mut f64,
    cap: usize,
) -> i32 {
    if section.is_null()
        || params.is_null()
        || out.is_null()
        || !(6..=256).contains(&n)
        || cap > 100000
    {
        return -1;
    }
    generate(
        std::slice::from_raw_parts(section, 2 * n),
        std::slice::from_raw_parts(params, 4),
        std::slice::from_raw_parts_mut(out, cap),
    )
    .map(|n| n as i32)
    .unwrap_or_else(|e| e)
}
#[test]
fn limits() {
    let mut buf = vec![0.; 5000];
    let a = [1., 0., 1., 0.1, 1., 1., 0.9, 1., 0.9, 0.1, 0.8, 0.1];
    let mut p = [0.03, 0.1, 0.03, 0.004];
    assert_eq!(generate(&a, &p, &mut buf), Ok(2 + 6 * 192 + 576 + 17 * 39));
    assert_eq!(generate(&a, &p, &mut buf[..10]), Err(-5));
    p[1] = f64::NAN;
    assert_eq!(generate(&a, &p, &mut buf), Err(-2));
}
