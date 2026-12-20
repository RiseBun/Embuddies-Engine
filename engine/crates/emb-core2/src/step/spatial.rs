// Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Modified spatial algebra from engine_util_spatial.c. Shared CPU and NVPTX.
type V = [f64; 3];
type Q = [f64; 4];
type S = [f64; 6];
type I = [S; 6];
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn add<const N: usize>(a: [f64; N], b: [f64; N]) -> [f64; N] {
    from_fn(|i| a[i] + b[i])
}
fn scale<const N: usize>(a: [f64; N], k: f64) -> [f64; N] {
    a.map(|x| x * k)
}
fn sub(a: V, b: V) -> V {
    add(a, scale(b, -1.))
}
fn cross([x, y, z]: V, [a, b, c]: V) -> V {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
fn unit<const N: usize>(i: usize) -> [f64; N] {
    from_fn(|j| if i == j { 1. } else { 0. })
}
fn rot([w, x, y, z]: Q, v: V) -> V {
    let u = [x, y, z];
    let t = scale(cross(u, v), 2.);
    add(v, add(scale(t, w), cross(u, t)))
}
fn pair(a: V, b: V) -> S {
    [a[0], a[1], a[2], b[0], b[1], b[2]]
}
fn ang(s: S) -> V {
    [s[0], s[1], s[2]]
}
fn lin(s: S) -> V {
    [s[3], s[4], s[5]]
}
fn motion(a: S, b: S) -> S {
    pair(
        cross(ang(a), ang(b)),
        add(cross(ang(a), lin(b)), cross(lin(a), ang(b))),
    )
}
fn force(a: S, b: S) -> S {
    pair(
        add(cross(ang(a), ang(b)), cross(lin(a), lin(b))),
        cross(ang(a), lin(b)),
    )
}
fn mv(m: &I, v: S) -> S {
    m.map(|row| dot(&row, &v))
}

fn mul([w, x, y, z]: [f64; 4], [a, b, c, d]: [f64; 4]) -> [f64; 4] {
    [
        w * a - x * b - y * c - z * d,
        w * b + x * a + y * d - z * c,
        w * c - x * d + y * a + z * b,
        w * d + x * c - y * b + z * a,
    ]
}

fn inertia_at(diagonal: V, mass: f64, r: V, u: Q) -> I {
    from_fn(|k| {
        let v = unit(k);
        let mut t = [0.; 3];
        for a in 0..3 {
            let axis = rot(u, unit(a));
            t = add(t, scale(axis, diagonal[a] * dot(&axis, &ang(v))))
        }
        let force = scale(add(lin(v), cross(ang(v), r)), mass);
        pair(add(t, cross(r, force)), force)
    })
}
