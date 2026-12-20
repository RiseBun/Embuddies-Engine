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
        input: None,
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
        limit_response: None,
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

#[test]
fn swept_thin_wall() {
    for sphere in [false, true] {
        let mut a = block([-0.03, 0., 0.], [0.003; 3], 1.);
        a.sphere = sphere;
        a.v[0] = 75.;
        let b = block([0.; 3], [0.0005, 1., 1.], 0.);
        let mut w = World::new(Model::new(vec![], 0.001, [0.; 3]).unwrap(), vec![a, b]).unwrap();
        w.advance(&[], 1).unwrap();
        assert!(
            (w.bodies()[0].p[0] + 0.0035).abs() < 1e-8,
            "{:?}",
            w.bodies()[0].p
        );
        assert!(w.bodies()[0].v[0].abs() < 1e-6);
        assert!((w.contacts.iter().map(|c| c.impulse[0]).sum::<f64>() - 75.).abs() < 1e-6);
    }
}

#[test]
fn swept_round_corner_and_rotated_wall() {
    let m = Model::new(vec![], 0.001, [0.; 3]).unwrap();
    for y in [0.0025, 0.0015] {
        let mut a = block([-0.03, 0.01 + y, 0.01 + y], [0.003; 3], 1.);
        a.sphere = true;
        a.v[0] = 75.;
        let b = block([0.; 3], [0.0005, 0.01, 0.01], 0.);
        let mut w = World::new(m.clone(), vec![b, a]).unwrap();
        w.advance(&[], 1).unwrap();
        if y > 0.002 {
            assert!(w.contacts.is_empty());
            assert!((w.bodies()[1].p[0] - 0.045).abs() < 1e-12);
        } else {
            assert_eq!(w.contacts.len(), 1);
            let n = w.contacts[0].normal;
            assert!((n[1] - 0.5).abs() < 1e-6 && (n[2] - 0.5).abs() < 1e-6);
        }
    }
    for sphere in [false, true] {
        let mut a = block([-0.018, -0.024, 0.], [0.003; 3], 1.);
        a.sphere = sphere;
        a.v = [45., 60., 0.];
        let mut b = block([0.; 3], [0.0005, 0.08, 0.08], 0.);
        b.quat = [0.8f64.sqrt(), 0., 0., 0.2f64.sqrt()];
        a.quat = b.quat;
        let mut w = World::new(m.clone(), vec![b, a]).unwrap();
        w.advance(&[], 1).unwrap();
        let p = w.bodies()[1].p;
        assert!((p[0] * 0.6 + p[1] * 0.8 + 0.0035).abs() < 1e-8);
    }
}
#[test]
fn swept_momentum_and_multiple_impacts() {
    let m = Model::new(vec![], 0.001, [0.; 3]).unwrap();
    let mut a = block([-0.03, 0., 0.], [0.003; 3], 1.);
    a.sphere = true;
    a.v[0] = 75.;
    let mut b = a.clone();
    b.p[0] = 0.03;
    b.v[0] = -75.;
    let mut w = World::new(m.clone(), vec![a.clone(), b.clone()]).unwrap();
    w.advance(&[], 1).unwrap();
    for (i, sign) in [-1., 1.].into_iter().enumerate() {
        assert!((w.bodies()[i].p[0] - sign * 0.003).abs() < 1e-8);
        assert!(w.bodies()[i].v[0].abs() < 1e-8);
    }
    b.p[0] = 0.;
    b.v[0] = 0.;
    let wall = block([0.02, 0., 0.], [0.0005, 1., 1.], 0.);
    let mut w = World::new(m, vec![a, b, wall]).unwrap();
    w.advance(&[], 1).unwrap();
    assert!(w.contacts.len() >= 3);
    assert!((w.bodies()[1].p[0] - 0.0165).abs() < 1e-8);
    assert!((w.bodies()[0].p[0] - 0.0105).abs() < 1e-8);
    assert_eq!(w.state.tick, 1);
}

#[test]
fn swept_event_limit_rolls_back() {
    let m = Model::new(vec![], 0.001, [0.; 3]).unwrap();
    let mut bodies = vec![block([0.; 3], [0.0005, 2., 2.], 0.)];
    for i in 0..17 {
        let mut ball = block(
            [-0.01 - 0.003 * i as f64, 0.05 * i as f64, 0.],
            [0.003; 3],
            1.,
        );
        ball.sphere = true;
        ball.v[0] = 75.;
        bodies.push(ball);
    }
    let mut w = World::new(m, bodies).unwrap();
    let initial = w.bodies()[1].p;
    assert_eq!(w.advance(&[], 1), Err("too many impacts within one tick"));
    assert_eq!(w.state.tick, 0);
    assert_eq!(w.bodies()[1].p, initial);
    assert!(w.contacts.is_empty());
}

fn striker(hinge: bool) -> World {
    let mut drive = slide(
        if hinge { [0., 0., 1.] } else { [1., 0., 0.] },
        if hinge { [0.; 3] } else { [-0.03, 0., 0.] },
    );
    drive.slide = !hinge;
    drive.kp = 0.;
    drive.damping = 0.;
    drive.limits = [-1., 1.];
    let mut jaw = block(if hinge { [0.1, 0., 0.] } else { [0.; 3] }, [0.003; 3], 0.);
    jaw.sphere = hinge;
    jaw.link = Some(0);
    let wall = block(
        if hinge { [0.1, 0.03, 0.] } else { [0.; 3] },
        if hinge {
            [0.05, 0.0005, 0.05]
        } else {
            [0.0005, 0.05, 0.05]
        },
        0.,
    );
    let mut w = World::new(model(vec![drive]), vec![jaw, wall]).unwrap();
    w.state.v[0] = if hinge { 750. } else { 75. };
    w
}
#[test]
fn slide_sweep_stops_and_transfers_momentum() {
    let mut w = striker(false);
    w.advance(&[0.], 1).unwrap();
    assert!((w.state.q[0] - 0.0265).abs() < 1e-8, "{:?}", w.state);
    assert!(w.state.v[0].abs() < 1e-6);
    assert!((w.contacts.iter().map(|c| c.impulse[0]).sum::<f64>() - 15.).abs() < 1e-6);
    let mut payload = block([0.; 3], [0.003; 3], 0.1);
    payload.friction = 0.;
    let mut drive = slide([1., 0., 0.], [-0.03, 0., 0.]);
    drive.damping = 0.;
    drive.kp = 0.;
    let mut w = World::new(model(vec![drive]), vec![w.bodies()[0].clone(), payload]).unwrap();
    w.state.v[0] = 75.;
    w.advance(&[0.], 1).unwrap();
    assert!((w.bodies()[1].v[0] - 50.).abs() < 1e-5);
    assert!((w.state.v[0] - 50.).abs() < 1e-5);
    assert!((w.bodies()[1].p[0] - 0.034).abs() < 1e-7);
}
#[test]
fn hinge_sweep_uses_moving_frame() {
    let mut w = striker(true);
    w.advance(&[0.], 1).unwrap();
    let y = 0.1 * w.state.q[0].sin();
    assert!((y - 0.0265).abs() < 0.0004, "{y}");
    assert!(w.state.v[0].abs() < 1e-5);
    assert!(!w.contacts.is_empty());
}

#[test]
fn sweep_accounts_for_ancestor_and_limit() {
    for limit in [0.02, 0.2] {
        let mut root = slide([1., 0., 0.], [-0.03, 0., 0.]);
        root.limits[1] = limit;
        root.damping = 0.;
        root.kp = 0.;
        let mut child = slide([0., 1., 0.], [0.; 3]);
        child.parent = Some(0);
        let mut tool = block([0.; 3], [0.003; 3], 0.);
        tool.link = Some(1);
        let wall = block([0.; 3], [0.0005, 0.05, 0.05], 0.);
        let mut w = World::new(model(vec![root, child]), vec![tool, wall]).unwrap();
        w.state.v[0] = 75.;
        w.advance(&[0.; 2], 1).unwrap();
        assert!((w.state.q[0] - limit.min(0.0265)).abs() < 1e-8);
        assert!(w.state.v[0].abs() < 1e-6);
        assert_eq!(w.contacts.is_empty(), limit < 0.0265);
    }
}
#[test]
fn sweep_does_not_duplicate_actuation_on_miss() {
    let mut drive = slide([0., 0., 1.], [0.; 3]);
    drive.slide = false;
    drive.kp = 0.;
    drive.damping = 0.;
    drive.limits = [-1., 1.];
    let mut tool = block([0.1, 0., 0.], [0.003; 3], 0.);
    tool.link = Some(0);
    let mut w = World::new(model(vec![drive]), vec![tool]).unwrap();
    w.advance_drive(&[0.], Some(&[750.]), 1).unwrap();
    assert!((w.state.q[0] - 0.75).abs() < 1e-10);
    assert!((w.state.v[0] - 750.).abs() < 1e-9);
    assert_eq!(w.state.tick, 1);
    assert!(w.contacts.is_empty());
}

#[test]
fn remote_and_corotating_colliders_do_not_split_drift() {
    // A tiny rotating tool would require thousands of subdivisions if the
    // rotating base were counted twice for two fingers on the same wrist.
    let mut drive = slide([0., 0., 1.], [0.; 3]);
    drive.slide = false;
    drive.kp = 0.;
    drive.damping = 0.;
    drive.limits = [-1., 1.];
    let mut finger = slide([0., 0., 1.], [0.; 3]);
    finger.parent = Some(0);
    let mut a = block([0.1, 0., 0.], [0.0001; 3], 0.);
    a.link = Some(1);
    let mut b = a.clone();
    b.link = Some(2);
    b.p[0] = 0.11;
    let obstacle = block([3., 0., 0.], [0.1; 3], 0.);
    let mut w = World::new(
        model(vec![drive, finger.clone(), finger]),
        vec![a, b, obstacle],
    )
    .unwrap();
    w.state.v[0] = 750.;
    w.advance(&[0.; 3], 1).unwrap();
    assert_eq!(w.state.q[0], 0.75);
    assert!(w.contacts.is_empty());
}

#[test]
fn stop_impulse_is_balanced_by_external_contact() {
    for dt in [0.001, 0.002] {
        let mut base = slide([1., 0., 0.], [0.; 3]);
        base.mass = 1.;
        base.kp = 0.;
        base.damping = 0.;
        let mut tool = base.clone();
        tool.parent = Some(0);
        tool.mass = 3.;
        tool.limits = [-0.003, 0.003];
        let mut bumper = block([0.; 3], [0.01; 3], 0.);
        bumper.sphere = true;
        bumper.link = Some(0);
        let wall = block([0.02, 0., 0.], [0.01, 0.1, 0.1], 0.);
        let mut w = World::new(
            Model::new(vec![base, tool], dt, [0.; 3]).unwrap(),
            vec![bumper, wall],
        )
        .unwrap();
        w.state.v[1] = 3.;
        w.advance(&[0., 0.], 1).unwrap();
        assert!(
            w.state.v.iter().all(|speed| speed.abs() < 1e-10),
            "{:?}",
            w.state
        );
        assert!(w.state.q[0].abs() < 1e-12);
        assert_eq!(w.state.q[1], 0.003);
        let impulse = w.contacts.iter().map(|c| c.impulse[0]).sum::<f64>();
        assert!((impulse - 9.).abs() < 1e-9, "{impulse}");
    }
}

#[test]
fn pyramid_holds_symmetric_support_without_drift() {
    let object = block([0., 0., 0.05], [0.05; 3], 0.2);
    let make = || World::new(model(vec![]), vec![floor(), object.clone()]).unwrap();
    assert!(make().with_pyramid(0.001, 1.).is_err());
    assert!(make().with_pyramid(0.02, f64::NAN).is_err());
    let mut w = make().with_pyramid(0.02, 1.).unwrap();
    w.advance(&[], 400).unwrap();
    let p = w.bodies()[1].p;
    assert!(p[0].abs() + p[1].abs() < 1e-10);
    assert!(p[2] < 0.05 && p[2] > 0.0495);
    let z = w.contacts.iter().map(|c| c.impulse[2]).sum::<f64>();
    assert!((z - 0.001962).abs() < 1e-7);
}

#[test]
fn pyramid_cone_and_zero_friction() {
    for mu in [0., 0.4] {
        let mut ground = floor();
        ground.friction = 0.;
        let mut object = block([0., 0., 0.0499], [0.05; 3], 0.2);
        object.friction = mu;
        object.v = [1., -0.4, 0.];
        let mut w = World::new(model(vec![]), vec![ground, object])
            .unwrap()
            .with_pyramid(0.02, 1.)
            .unwrap();
        w.advance(&[], 1).unwrap();
        assert!(!w.contacts.is_empty());
        for c in &w.contacts {
            let [x, y, z] = c.impulse;
            assert!(z >= 0. && x.abs() + y.abs() <= mu * z + 1e-12);
        }
        if mu == 0. {
            assert_eq!(w.bodies()[1].v[0], 1.);
        } else {
            assert!(w.bodies()[1].v[0] < 1.);
        }
    }
}

#[test]
fn load_is_applied_once_even_during_swept_impact() {
    let m = Model::new(vec![], 0.001, [0.; 3]).unwrap();
    let mut sphere = block([-0.03, 0., 0.], [0.003; 3], 1.);
    sphere.sphere = true;
    sphere.friction = 0.;
    sphere.v[0] = 75.;
    let wall = block([0.; 3], [0.0005, 0.05, 0.05], 0.);
    let mut world = World::new(m, vec![wall, sphere]).unwrap();
    let force = [0., 10., 0., 0., 0., 0.];
    for bad in [
        &[force, force][..],
        &[force][..],
        &[[0.; 6], [f64::NAN; 6]][..],
    ] {
        assert!(world.advance_loaded(&[], None, bad, 1).is_err());
        assert_eq!(world.state.tick, 0);
    }
    world
        .advance_loaded(&[], None, &[[0.; 6], force], 1)
        .unwrap();
    assert!(!world.contacts.is_empty());
    assert!((world.bodies()[1].v[1] - 0.01).abs() < 1e-10);
}

#[test]
fn measured_support_includes_external_force() {
    let b = block([0., 0., 0.05], [0.05; 3], 1.);
    let mut world = World::new(model(vec![]), vec![floor(), b]).unwrap();
    world
        .advance_loaded(&[], None, &[[0.; 6], [0., 0., -5., 0., 0., 0.]], 120)
        .unwrap();
    let reaction = world.contacts.iter().map(|c| c.impulse[2]).sum::<f64>() / 0.001;
    assert!((reaction - 14.81).abs() < 1e-5, "reaction={reaction}");
}

#[test]
fn tactile_confirmation_requires_unbroken_bilateral_preload() {
    use emb_dynamics::contact::reflex_streak;
    let pad = [10., 3., 4., 0., 0., 0.];
    let normal = [10., 0., 0., 0., 0., 0.];
    let mut run = 0;
    for (pair, expected) in [
        ([pad, normal], 1),
        ([pad, [0.; 6]], 0),
        ([normal, pad], 1),
        ([normal, normal], 0),
        ([normal, pad], 1),
        ([pad, normal], 2),
    ] {
        run = reflex_streak(pair, 0.1, 0.5, run).unwrap();
        assert_eq!(run, expected);
    }
    assert_eq!(reflex_streak([pad, [f64::NAN; 6]], 0.1, 0.5, run), None);
    assert_eq!(reflex_streak([pad, pad], 0.1, f64::INFINITY, run), None);
}

#[test]
fn reflex_is_independent_of_force_unit_scale_and_shear_sign() {
    use emb_dynamics::contact::reflex_streak;
    for s in [1e-200, 1., 1e200] {
        let p = [4. * s, -3. * s, -4. * s, 0., 0., 0.];
        assert_eq!(reflex_streak([p, p], s, 1.2, 0), Some(1));
        assert_eq!(reflex_streak([p, p], s, 1.3, 0), Some(0));
    }
}
