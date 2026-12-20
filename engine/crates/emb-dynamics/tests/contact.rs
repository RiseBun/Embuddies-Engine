use emb_dynamics::{
    contact::{Body, World},
    Link, Model,
};
fn block(p: [f64; 3], half: [f64; 3], mass: f64) -> Body {
    Body {
        link: None,
        sphere: false,
        hull: None,
        inertial: None,
        half,
        mass,
        friction: 0.7,
        p,
        quat: [1., 0., 0., 0.],
        v: [0.; 3],
        w: [0.; 3],
    }
}
fn floor() -> Body {
    block([0., 0., -0.05], [2., 2., 0.05], 0.)
}
fn model(links: Vec<Link>) -> Model {
    Model::new(links, 0.001, [0., 0., -9.81]).unwrap()
}
#[test]
fn drop_and_slide() {
    for sphere in [true, false] {
        let mut object = block([0., 0., 0.25], [0.05; 3], 0.2);
        object.sphere = sphere;
        let mut w = World::new(model(vec![]), vec![floor(), object]).unwrap();
        w.advance(&[], 1000).unwrap();
        assert!((w.bodies()[1].p[2] - 0.05).abs() < 2e-5);
        let support = w.contacts.iter().map(|c| c.impulse[2]).sum::<f64>() / 0.001;
        assert!((support - 1.962).abs() < 1e-4);
    }
    let mut object = block([0., 0., 0.05], [0.12, 0.12, 0.05], 0.2);
    object.v[0] = 1.;
    let mut w = World::new(model(vec![]), vec![floor(), object]).unwrap();
    w.advance(&[], 500).unwrap();
    assert!((w.bodies()[1].p[0] - 1. / (2. * 0.7 * 9.81)).abs() < 0.002);
}
fn slide(axis: [f64; 3], offset: [f64; 3]) -> Link {
    Link {
        parent: None,
        slide: true,
        axis,
        offset,
        com: [0.; 3],
        mass: 0.2,
        rest: [1., 0., 0., 0.],
        gravcomp: 1.,
        inertia: [[0.001, 0., 0.], [0., 0.001, 0.], [0., 0., 0.001]],
        armature: 0.,
        damping: 40.,
        kp: 2000.,
        home: 0.,
        kd: 0.,
        effort: f64::MAX,
        coupled: None,
        limits: [-0.1, 0.3],
    }
}
fn lift(mu: f64) -> f64 {
    let mut links = vec![slide([0., 0., 1.], [0.; 3])];
    let mut bodies = vec![floor(), block([0., 0., 0.04], [0.03, 0.03, 0.04], 0.1)];
    bodies[1].friction = mu;
    for sign in [-1., 1.] {
        let mut jaw = block([0.; 3], [0.01, 0.025, 0.03], 0.);
        jaw.link = Some(links.len());
        bodies.push(jaw);
        let mut drive = slide([-sign, 0., 0.], [0.055 * sign, 0., 0.04]);
        drive.parent = Some(0);
        links.push(drive)
    }
    let mut w = World::new(model(links), bodies).unwrap();
    w.advance(&[0., 0.019, 0.019], 300).unwrap();
    assert!((w.state.q[1] + w.state.q[2] - 0.030).abs() < 0.0001);
    for k in 1..=500 {
        w.advance(&[0.0002 * k as f64, 0.019, 0.019], 1).unwrap();
    }
    w.advance(&[0.1, 0.019, 0.019], 300).unwrap();
    let z = w.bodies()[1].p[2];
    println!("mu={mu} z={z}");
    w.advance(&[0.1, 0., 0.], 500).unwrap();
    assert!((w.bodies()[1].p[2] - 0.04).abs() < 0.0001);
    z
}
#[test]
fn friction_required_for_pick() {
    assert!(lift(0.8) > 0.13);
    assert!(lift(0.) < 0.041)
}

#[test]
fn combined_effort_is_limited_before_integration() {
    let mut l = slide([1., 0., 0.], [0.; 3]);
    l.effort = 1.;
    l.damping = 0.;
    let mut w = World::new(model(vec![l]), vec![]).unwrap();
    let before = w.state.clone();
    assert!(w.advance_drive(&[0.], Some(&[f64::NAN]), 1).is_err());
    assert_eq!(w.state, before);
    w.advance_drive(&[0.001], Some(&[-2.]), 1).unwrap();
    assert_eq!(w.state.v, [0.]);
    w.advance_drive(&[0.001], Some(&[2.]), 1).unwrap();
    assert!((w.state.v[0] - 0.005).abs() < 1e-12);
}

#[test]
fn device_contact_roundtrip_rejects_malformed_rows() {
    use emb_dynamics::contact::{BODY_WORDS, HIT_WORDS};
    let mut w = World::new(
        model(vec![]),
        vec![floor(), block([0., 0., 0.05], [0.05; 3], 0.2)],
    )
    .unwrap();
    let mut mirror = w.clone();
    w.advance(&[], 10).unwrap();
    let (_, row) = w.device_record().unwrap();
    assert!(row[3] > 0.);
    let pair = 4 + BODY_WORDS * 2;
    let initial = mirror.device_record().unwrap().1;
    for (i, val) in [
        (3, 1.5),
        (3, 65.),
        (pair, 0.1),
        (pair + 1, 2.),
        (pair + HIT_WORDS - 1, f64::NAN),
        (4 + BODY_WORDS + 3, 0.),
    ] {
        let mut invalid = row.clone();
        invalid[i] = val;
        assert!(mirror.sync_device(&invalid, 10).is_err());
        assert_eq!(mirror.device_record().unwrap().1, initial);
        assert_eq!(mirror.state.tick, 0);
    }
    mirror.sync_device(&row, 10).unwrap();
    assert_eq!(mirror.device_record().unwrap().1, row);
    assert_eq!(mirror.state.tick, 10);
}
#[test]
fn packed_geometry_keeps_topology() {
    use emb_dynamics::convex::Hull;
    let mut cyl = block([0., 0., 0.05], [0.02, 0.02, 0.05], 0.2);
    cyl.hull = Some(Hull::cylinder(0.02, 0.05).unwrap().shared());
    let w = World::new(model(vec![]), vec![floor(), cyl]).unwrap();
    let g = w.device_geometry();
    for (i, header) in [[8, 6, 12, 3, 0, 1], [96, 50, 144, 25, 1, 0]]
        .iter()
        .enumerate()
    {
        let off = g[i] as usize;
        assert_eq!(&g[off..off + 6], header);
        let [v, p, e, d, _, _] = *header;
        let edges = off + 6 + (3 * v + 4 * p) as usize;
        assert!(g[edges..edges + 2 * e as usize].iter().all(|&j| j < v));
        assert_eq!(
            edges + (2 * e + 3 * d) as usize + 6,
            if i == 0 { g[1] as usize } else { g.len() }
        );
    }
}

#[test]
fn sliding_is_independent_of_tangent_basis() {
    let mut distances: Vec<f64> = vec![];
    for theta in [0f64, 0.31, 0.73, 1.13] {
        let (s, c) = theta.sin_cos();
        let mut floor = floor();
        floor.friction = 0.36;
        let mut object = block([0., 0., 0.025], [0.06, 0.0375, 0.025], 0.225);
        object.quat = [(theta / 2.).cos(), 0., 0., (theta / 2.).sin()];
        object.v = [0.85 * c, 0.85 * s, 0.];
        object.friction = 0.36;
        let mut w = World::new(model(vec![]), vec![floor, object]).unwrap();
        w.advance(&[], 320).unwrap();
        let [x, y, _] = w.bodies()[1].p;
        let distance = x * c + y * s;
        assert!((x * s - y * c).abs() < 1e-5);
        assert!((distance - 0.85 * 0.85 / (2. * 0.36 * 9.81)).abs() < 0.001);
        for other in &distances {
            assert!((distance - *other).abs() < 1e-6);
        }
        distances.push(distance);
    }
}

#[test]
fn resting_tower_and_chunked_steps() {
    for count in [2, 4, 6, 8] {
        let mut bodies = vec![floor()];
        for i in 0..count {
            bodies.push(block(
                [0., 0., 0.025 + 0.05 * i as f64],
                [0.06, 0.0375, 0.025],
                0.225,
            ));
        }
        let mut w = World::new(model(vec![]), bodies).unwrap();
        let mut clone = w.clone();
        let mut peak = 0f64;
        let mut min = f64::INFINITY;
        let mut max = 0f64;
        for i in 0..50 {
            w.advance(&[], 20).unwrap();
            for b in &w.bodies()[1..] {
                peak = peak.max(b.p[0].hypot(b.p[1]));
            }
            if i >= 40 {
                let z = w.bodies()[count].p[2];
                min = min.min(z);
                max = max.max(z);
            }
        }
        clone.advance(&[], 1000).unwrap();
        for (left, right) in clone.bodies().iter().zip(w.bodies()) {
            assert_eq!(left.p, right.p);
            assert_eq!(left.v, right.v);
        }
        eprintln!("layers {count} drift {peak:e} jitter {:e}", max - min);
        assert!(peak < 0.0002 && max - min < 0.00002);
        assert!((max - (count as f64 * 0.05 - 0.025)).abs() < 0.0002);
    }
}

#[test]
fn shared_floor_does_not_change_slide_when_a_tower_is_added() {
    let mut payload = block([-0.8, 0., 0.025], [0.06, 0.0375, 0.025], 0.225);
    payload.v = [0.57, 0.38, 0.];
    let mut single = World::new(model(vec![]), vec![floor(), payload.clone()]).unwrap();
    let mut bodies = vec![floor(), payload];
    for i in 0..4 {
        bodies.push(block(
            [0.5, 0., 0.025 + 0.05 * i as f64],
            [0.06, 0.0375, 0.025],
            0.225,
        ));
    }
    let mut scene = World::new(model(vec![]), bodies).unwrap();
    for _ in 0..10 {
        single.advance(&[], 10).unwrap();
        scene.advance(&[], 10).unwrap();
        for j in 0..3 {
            assert!((single.bodies()[1].p[j] - scene.bodies()[1].p[j]).abs() < 1e-8);
        }
    }
}
