#[cfg(test)]
mod tree_regression {
    use super::*;
    impl Equations<'_> {
        fn project_reference(
            &self,
            q: &[f64],
            v: &[f64],
            f: &mut [Frame],
            m: &mut [f64],
            b: &mut [f64],
        ) {
            let n = self.links.len();
            m.fill(0.);
            self.frames(q, v, f);
            for (i, l) in self.links.iter().enumerate() {
                let t = f[i];
                let c = rotate(t.r, l.com);
                let center = add(t.p, c);
                let inertia = |x: V| rotate(t.r, rotate(l.inertia, t.r.map(|e| dot(e, x))));
                let force = mul(add(t.at(c), mul(self.gravity, l.gravcomp)), l.mass);
                let torque = add(inertia(t.alpha), cross(t.w, inertia(t.w)));
                m[i * n + i] += l.armature;
                b[i] = 0.;
                // Project each COM wrench and spatial inertia onto ancestor Jacobians.
                let jac = |j: usize| {
                    if self.links[j].slide {
                        (f[j].axis, [0.; 3])
                    } else {
                        (cross(f[j].axis, sub(center, f[j].p)), f[j].axis)
                    }
                };
                let mut row = Some(i);
                while let Some(j) = row {
                    let (u, w) = jac(j);
                    let iw = inertia(w);
                    b[j] -= dot(u, force) + dot(w, torque);
                    let mut col = row;
                    while let Some(k) = col {
                        let (x, y) = jac(k);
                        m[j * n + k] += l.mass * dot(u, x) + dot(iw, y);
                        col = self.links[k].parent;
                    }
                    row = self.links[j].parent;
                }
            }
        }
    }
    #[test]
    fn independent_projection_and_inverse() {
        for n in [1usize, 3, 7, 12, 32, 64] {
            for topology in 0..3 {
                let links: Vec<Link> = (0..n)
                    .map(|i| {
                        let parent = match topology {
                            0 => i.checked_sub(1),
                            1 => i.checked_sub(1).map(|j| j / 2),
                            _ => {
                                if i % 5 == 0 {
                                    None
                                } else {
                                    Some(i - 1)
                                }
                            }
                        };
                        Link {
                            input: None,
                            parent,
                            slide: i % 3 == 1,
                            offset: [0.1, -0.12, 0.07],
                            axis: ID[i % 3],
                            com: [0.02, -0.17, 0.09],
                            mass: 1. + i as f64 / 20.,
                            rest: [0.8, 0., 0.6, 0.],
                            gravcomp: 0.1 * (i % 4) as f64,
                            inertia: [[0.08, 0.005, 0.], [0.005, 0.07, 0.], [0., 0., 0.06]],
                            armature: 0.01,
                            damping: 0.1,
                            kp: 1.,
                            home: 0.,
                            kd: 0.,
                            effort: 10.,
                            coupled: None,
                            limits: [-2., 2.],
                            limit_response: None,
                        }
                    })
                    .collect();
                let e = Equations {
                    sections: &[],
                    fluid: Fluid::default(),
                    tendons: &[],
                    integrator: Integrator::Euler,
                    pattern: &MassPattern::new(&links),
                    links: &links,
                    dt: 0.001,
                    gravity: [1., 2., -9.81],
                };
                let vector = |a: f64| {
                    (0..n)
                        .map(|i| ((i as f64 + 1.) * a).sin())
                        .collect::<Vec<_>>()
                };
                let (q, v, acc) = (vector(0.21), vector(1.1), vector(0.7));
                let mut f = vec![e.root(); n];
                let mut m = vec![0.; e.pattern.words];
                let mut b = vec![0.; n];
                let (mut a, mut c) = (vec![0.; n * n], b.clone());
                e.project_reference(&q, &v, &mut f, &mut a, &mut c);
                e.assemble(&q, &v, &mut f, &mut m, &mut b);
                let tau = e.inverse_tree(&q, &v, &acc, &mut f);
                for i in 0..n {
                    assert!((b[i] - c[i]).abs() < 1e-8);
                    let mut t = -c[i];
                    for j in 0..n {
                        let entry = if i >= j && e.pattern.has(i, j) {
                            m[e.pattern.index(i, j)]
                        } else {
                            0.
                        };
                        assert!((entry - a[i * n + j]).abs() < 1e-8);
                        t += a[i.max(j) * n + i.min(j)] * acc[j];
                    }
                    assert!((tau[i] - t).abs() < 1e-8);
                    b[i] += tau[i];
                }
                e.pattern.factor(&mut m, n).unwrap();
                e.pattern.apply(&m, &mut b);
                for i in 0..n {
                    assert!((b[i] - acc[i]).abs() < 1e-8)
                }
                assert!(e.pattern.words <= n * (n + 1) / 2);
                if topology == 1 && n == 64 {
                    assert_eq!(e.pattern.words, 328)
                }
                if n < 7 {
                    continue;
                }
                // Several followers share a master, including across roots.
                let mut coupled = links.clone();
                for i in 3..n {
                    if i % 4 != 0 {
                        coupled[i].coupled = Some(i % 3);
                    }
                }
                let reduced = Equations {
                    sections: &[],
                    fluid: Fluid::default(),
                    tendons: &[],
                    integrator: Integrator::Euler,
                    links: &coupled,
                    pattern: &MassPattern::new(&coupled),
                    dt: 0.,
                    gravity: e.gravity,
                };
                let mut lower = vec![0.; n * n];
                let mut rhs = vec![0.; n];
                for i in 0..n {
                    let row = coupled[i].coupled.unwrap_or(i);
                    rhs[row] += c[i] - q[i] - coupled[i].damping * v[i];
                    for j in 0..n {
                        let col = coupled[j].coupled.unwrap_or(j);
                        if row >= col {
                            lower[row * n + col] += a[i.max(j) * n + i.min(j)];
                        }
                    }
                    if row != i {
                        lower[i * n + i] = 1.;
                    }
                }
                solve(&mut lower, &mut rhs, n).unwrap();
                let mut packed = vec![0.; reduced.pattern.words];
                reduced
                    .factor(&q, &v, &vec![0.; n], None, &mut f, &mut packed, &mut b)
                    .unwrap();
                for i in 0..n {
                    assert!(
                        (rhs[i] - b[i]).abs() < 1e-8,
                        "n={n} topology={topology} row={i}: {} {}",
                        rhs[i],
                        b[i]
                    );
                }
            }
        }
    }
}
