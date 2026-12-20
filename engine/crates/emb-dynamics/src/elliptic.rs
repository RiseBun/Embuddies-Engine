// Dual of the MuJoCo condim=3 elliptic contact cost. R is diagonal in
// contact space. Unlike a sequential Coulomb clamp, projecting the full
// block allows slip and normal reaction to change together.
fn project_cone(x: V, mu: f64) -> V {
    let t = tangent_norm(x[1], x[2]);
    if x[0] >= 0. && t <= mu * x[0] {
        return x;
    }
    if x[0] + mu * t <= 0. {
        return [0.; 3];
    }
    let n = (x[0] + mu * t) / (1. + mu * mu);
    let scale = mu * n / t;
    [n, scale * x[1], scale * x[2]]
}
fn prepare_ellipses(rows: &mut [Constraint], ratio: f64) {
    // J M^-1 J' is positive semidefinite. Its trace plus max(R)
    // bounds the Lipschitz constant even across a shared articulated tree.
    let mut bound = [0.; MAX_COLLIDERS];
    for c in rows.iter() {
        bound[c.island] +=
            c.rows[0].den + c.rows[1].den + c.rows[2].den + c.softness.max(c.softness / ratio);
    }
    for c in rows.iter_mut() {
        c.pyramid.step = 1. / bound[c.island];
    }
}
fn solve_ellipse(
    c: &mut Constraint,
    bodies: &[Body],
    pair: [usize; 2],
    v: &[f64],
    ratio: f64,
    momentum: f64,
) -> f64 {
    let p = &mut c.pyramid;
    let old = c.lambda;
    let candidate = core::array::from_fn(|k| {
        let r = if k == 0 {
            c.softness
        } else {
            c.softness / ratio
        };
        old[k] + p.step * (p.target[k] - c.rows[k].speed(bodies, pair, v) - r * old[k])
    });
    let x = project_cone(candidate, c.mu);
    let mut change = 0f64;
    for i in 0..3 {
        let d = x[i] - p.previous[i];
        change = change.max(d.abs()).max((x[i] - old[i]).abs());
        let next = if d.abs() < 1e-15 {
            x[i]
        } else {
            x[i] + momentum * d
        };
        p.previous[i] = x[i];
        p.edges[i] = next;
        p.delta[i] = next - old[i];
        c.lambda[i] = next;
    }
    change
}

#[cfg(all(test, not(target_arch = "nvptx64")))]
mod cone_test {
    use super::*;
    #[test]
    fn projection_and_polar_residual() {
        for mu in [0., 0.03, 0.5, 1., 3.] {
            for n in [-2., -0.1, 0., 0.5, 10.] {
                for t in [[0., 0.], [1., 0.], [0.6, 0.8], [-3., 4.]] {
                    let x = [n, t[0], t[1]];
                    let p = project_cone(x, mu);
                    let r = sub(x, p);
                    assert!(p[0] >= 0. && tangent_norm(p[1], p[2]) <= p[0] * mu + 1e-12);
                    assert!(r[0] + mu * tangent_norm(r[1], r[2]) <= 1e-12);
                    assert!(dot(p, r).abs() < 1e-11);
                }
            }
        }
    }
}
