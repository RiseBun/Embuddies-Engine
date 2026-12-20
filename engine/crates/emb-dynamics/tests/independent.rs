use emb_dynamics::{batch, Link, Model};
fn slider() -> Link {
    Link {
        input: None,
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
        limit_response: None,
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

fn chain(mass: f64, hinge: bool) -> Vec<Link> {
    let mut parent = slider();
    parent.slide = !hinge;
    let mut tip = parent.clone();
    tip.parent = Some(0);
    tip.mass = mass;
    tip.inertia[2][2] = mass;
    tip.limits = [-0.003, 0.003];
    vec![parent, tip]
}
#[test]
fn joint_stop_conserves_unconstrained_momentum() {
    for hinge in [false, true] {
        for sign in [-1., 1.] {
            let m = Model::new(chain(3., hinge), 0.002, [0.; 3]).unwrap();
            let mut s = m.zero();
            s.v[1] = sign * 3.;
            m.advance(&mut s, &[0.; 2], 1).unwrap();
            assert!((s.v[0] - sign * 2.25).abs() < 1e-12, "{s:?}");
            assert_eq!(s.v[1], 0.);
            assert!((s.q[0] - sign * 0.00225).abs() < 1e-12);
            assert_eq!(s.q[1], sign * 0.003);
            assert_eq!(s.tick, 1);
        }
    }
}
#[test]
fn joint_stop_boundary_release_and_second_event() {
    let mut links = chain(3., false);
    links[0].limits[1] = 0.001;
    let m = Model::new(links, 0.002, [0.; 3]).unwrap();
    let mut s = m.zero();
    s.v[1] = 3.;
    m.advance(&mut s, &[0.; 2], 1).unwrap();
    assert_eq!(s.q, [0.001, 0.003]);
    assert!(s.v.iter().all(|x| x.abs() < 1e-10));
    s.v = [-0.1, -0.2].to_vec();
    m.advance(&mut s, &[0.; 2], 1).unwrap();
    assert_eq!(s.v, [-0.1, -0.2]);
}
#[test]
fn joint_stop_at_tick_end_and_mimic() {
    let mut links = chain(1., false);
    let mut other = links[1].clone();
    other.mass = 2.;
    other.coupled = Some(1);
    links.push(other);
    let m = Model::new(links, 0.001, [0.; 3]).unwrap();
    let mut s = m.zero();
    s.v = vec![0., 3., 3.];
    m.advance(&mut s, &[0.; 3], 1).unwrap();
    assert_eq!(s.q, [0., 0.003, 0.003]);
    assert!((s.v[0] - 2.25).abs() < 1e-12);
    assert_eq!(s.v[1..], [0., 0.]);
}

#[test]
fn compliant_stop_rebounds_and_conserves_momentum() {
    for hinge in [false, true] {
        let mut links = chain(3., hinge);
        links[1].limit_response = Some([0.0002, 1.]);
        let m = Model::new(links, 1e-5, [0.; 3]).unwrap();
        let mut s = m.zero();
        s.v[1] = 3.;
        m.advance(&mut s, &[0.; 2], 110).unwrap();
        assert!(s.q[1] > 0.003);
        m.advance(&mut s, &[0.; 2], 90).unwrap();
        assert!((s.q[1] - 0.0029353831528721236).abs() < 1e-11);
        assert!((s.v[1] + 0.3743307160739525).abs() < 1e-10);
        assert!((4. * s.v[0] + 3. * s.v[1] - 9.).abs() < 1e-10);
    }
}

#[test]
fn compliant_stop_validation() {
    for params in [[0.003, 1.], [0.01, 0.49], [0.01, f64::NAN]] {
        let mut link = slider();
        link.limit_response = Some(params);
        assert!(Model::new(vec![link], 0.002, [0.; 3]).is_err());
    }
    let mut follower = slider();
    follower.coupled = Some(0);
    follower.limit_response = Some([0.01, 1.]);
    assert!(Model::new(vec![slider(), follower], 0.002, [0.; 3]).is_err());
}

#[test]
fn hybrid_time_steps_and_deterministic_workers() {
    use emb_dynamics::Integrator::*;
    let modes = [Euler, Rk4, ImplicitFast, Implicit];
    let models: Vec<_> = modes
        .iter()
        .map(|&mode| {
            let mut link = slider();
            link.input = Some([1., -100., 100.]);
            link.kd = 8.;
            link.damping = 2.;
            Model::new(vec![link], 0.01, [0.; 3])
                .unwrap()
                .with_integrator(mode)
        })
        .collect();
    let mut states: Vec<_> = models.iter().map(Model::zero).collect();
    let u = vec![vec![1.]; 4];
    batch(&models, &mut states, &u, 1, 3).unwrap();
    let rk = 0.01 * (1. - 0.1 / 2. + 0.01 / 6. - 0.001 / 24.);
    for (s, expected) in states.iter().zip([0.01 / 1.02, rk, 0.01 / 1.1, 0.01 / 1.1]) {
        assert!((s.v[0] - expected).abs() < 1e-14);
        assert_eq!(s.tick, 1);
    }
    let mut serial = states.clone();
    batch(&models, &mut states, &u, 100, 4).unwrap();
    batch(&models, &mut serial, &u, 100, 1).unwrap();
    assert_eq!(serial, states);
    let mut bad = u;
    bad[3][0] = f64::NAN;
    assert!(batch(&models, &mut states, &bad, 1, 4).is_err());
    assert_eq!(serial, states);
}
