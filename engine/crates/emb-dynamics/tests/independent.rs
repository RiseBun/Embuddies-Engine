use emb_dynamics::{batch, Link, Model};
fn slider() -> Link {
    Link {
        parent: None,
        slide: true,
        offset: [0.; 3],
        axis: [0., 0., 1.],
        com: [0.; 3],
        mass: 1.,
        inertia: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        rest: [1., 0., 0., 0.],
        gravcomp: 0.,
        armature: 0.,
        damping: 0.,
        kp: 0.,
        home: 0.,
        kd: 0.,
        effort: f64::MAX,
        coupled: None,
        limits: [-1., 1.],
    }
}
#[test]
fn gravity_limits_replay() {
    let m = Model::new(vec![slider()], 0.002, [0., 0., -9.81]).unwrap();
    let mut s = m.zero();
    m.advance(&mut s, &[0.], 100).unwrap();
    assert!((s.v[0] + 1.962).abs() < 1e-12);
    let mut copy = s.clone();
    m.advance(&mut s, &[0.], 500).unwrap();
    m.advance(&mut copy, &[0.], 500).unwrap();
    assert_eq!(copy, s);
    assert_eq!(s.q, [-1.]);
    assert_eq!(s.v, [0.]);
}
#[test]
fn invalid_topology() {
    let mut l = slider();
    l.parent = Some(0);
    assert!(Model::new(vec![l], 0.002, [0.; 3]).is_err());
}
#[test]
fn transactional() {
    let m = Model::new(vec![slider()], 0.002, [0., 0., -9.81]).unwrap();
    let mut s = vec![m.zero(); 8];
    let start = s.clone();
    let mut u = vec![vec![0.]; 8];
    u[7].clear();
    assert!(batch(&vec![m; 8], &mut s, &u, 10, 4).is_err());
    assert_eq!(s, start);
}

#[test]
fn coupled_slider_transmits_external_load() {
    let mut a = slider();
    a.home = 0.03;
    a.limits = [0.01, 0.08];
    let mut b = a.clone();
    b.mass = 3.;
    b.axis = [0., 0., -1.];
    b.coupled = Some(0);
    let model = Model::new(vec![a, b], 0.001, [0., 0., -10.]).unwrap();
    let mut state = model.zero();
    let (_, _, j, tau) = model.evaluate(&state, &[1., 1.], 1, [0.; 3]).unwrap();
    assert_eq!(j[1][2], -1.);
    assert_eq!(tau, [11., -27.]);
    model.advance(&mut state, &[0.03; 2], 1).unwrap();
    assert_eq!(state.q[0], state.q[1]);
    assert_eq!(state.v, [0.005; 2]);
}

#[test]
fn bounded_tool_targets() {
    let model = Model::new(vec![slider()], 0.002, [0.; 3]).unwrap();
    let r = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let q = model
        .solve_tool(&[0.], 0, [0., 0., 0.1], [0., 0., 0.6], r)
        .unwrap();
    assert!((q[0] - 0.5).abs() < 1e-5);
    assert!(model.solve_tool(&q, 0, [0.; 3], [0., 0., 1.5], r).is_err());
    assert!(model.solve_tool(&q, 0, [0.; 3], [f64::NAN; 3], r).is_err());
    assert!(model.solve_tool(&q, 2, [0.; 3], [0.; 3], r).is_err());
}
