//! Translational sweep of a simple XY polygon through increasing Z sections.
pub type Mesh = (Vec<[f64; 3]>, Vec<[usize; 3]>);
pub fn sweep(mut profile: Vec<[f64; 2]>, path: Vec<[f64; 3]>) -> Result<Mesh, String> {
    let n = profile.len();
    if n < 3
        || path.len() < 2
        || n.saturating_mul(path.len()) > 2_000_000
        || !profile
            .iter()
            .flatten()
            .chain(path.iter().flatten())
            .all(|x| x.is_finite())
        || path.windows(2).any(|w| w[1][2] <= w[0][2])
    {
        return Err("invalid sweep sections".into());
    }
    let area = (0..n)
        .map(|i| {
            let a = profile[i];
            let b = profile[(i + 1) % n];
            a[0] * b[1] - a[1] * b[0]
        })
        .sum::<f64>();
    if area.abs() < 1e-12 {
        return Err("degenerate profile".into());
    }
    if area < 0. {
        profile.reverse()
    }
    let cap = earcutr::earcut(
        &profile.iter().flatten().copied().collect::<Vec<_>>(),
        &[],
        2,
    )
    .map_err(|_| "triangulation")?;
    if cap.len() != 3 * (n - 2) {
        return Err("invalid polygon".into());
    }
    let mut v = Vec::new();
    let mut f = Vec::new();
    for (k, [x, y, z]) in path.iter().enumerate() {
        for (i, [u, w]) in profile.iter().enumerate() {
            v.push([x + u, y + w, *z]);
            if k > 0 {
                let a = (k - 1) * n + i;
                let b = (k - 1) * n + (i + 1) % n;
                f.push([a, b, b + n]);
                f.push([a, b + n, a + n]);
            }
        }
    }
    let l = v.len() - n;
    for t in cap.chunks_exact(3) {
        f.push([t[2], t[1], t[0]]);
        f.push([l + t[0], l + t[1], l + t[2]]);
    }
    Ok((v, f))
}
#[test]
fn check_sweep() {
    let p = vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
    assert!(sweep(p.clone(), vec![[0.; 3]; 2]).is_err());
    assert_eq!(sweep(p, vec![[0.; 3], [1.; 3]]).unwrap().1.len(), 12);
}
