/// Robust horizontal section fits, normalized x centre, half span and median depth.
/// # Safety
/// mask and depth are contiguous n*n arrays. output contains 3*n doubles without aliasing.
#[no_mangle]
pub unsafe extern "C" fn emb_sections(
    mask: *const u8,
    depth: *const f64,
    n: usize,
    out: *mut f64,
) -> i32 {
    if n < 4 || n > 192 || mask.is_null() || depth.is_null() || out.is_null() {
        return -1;
    }
    let m = std::slice::from_raw_parts(mask, n * n);
    let z = std::slice::from_raw_parts(depth, n * n);
    let o = std::slice::from_raw_parts_mut(out, 3 * n);
    for y in 0..n {
        let xs: Vec<_> = (0..n).filter(|&x| m[y * n + x] > 0).collect();
        let mut ds: Vec<_> = xs
            .iter()
            .map(|x| z[y * n + x])
            .filter(|v| v.is_finite() && *v > 0.)
            .collect();
        ds.sort_by(f64::total_cmp);
        if xs.is_empty() {
            o[3 * y..3 * y + 3].fill(f64::NAN);
            continue;
        }
        let a = xs[xs.len() / 40] as f64;
        let b = xs[xs.len() - 1 - xs.len() / 40] as f64 + 1.;
        o[3 * y] = (a + b) / (2. * n as f64) - 0.5;
        o[3 * y + 1] = (b - a) / (2. * n as f64);
        o[3 * y + 2] = ds.get(ds.len() / 2).copied().unwrap_or(f64::NAN);
    }
    0
}
#[test]
fn plane() {
    let mut a = [0.; 12];
    unsafe {
        assert_eq!(
            emb_sections([1; 16].as_ptr(), [2.; 16].as_ptr(), 4, a.as_mut_ptr()),
            0
        )
    }
    assert_eq!(a[..3], [0., 0.5, 2.]);
}
