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
