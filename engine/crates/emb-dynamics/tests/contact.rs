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
