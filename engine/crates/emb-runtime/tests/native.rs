use emb_dynamics::{contact::World, Model};
use emb_runtime::native::NativeRuntime;

fn empty() -> NativeRuntime {
    let m = Model::new(vec![], 0.001, [0., 0., -9.81]).unwrap();
    NativeRuntime::new(World::new(m, vec![]).unwrap())
}

#[test]
fn bound_to_one_writer() {
    let mut w = empty();
    let mut other = w.clone();
    let d = w
        .predict(vec![vec![]], vec![vec![vec![]; 10]; 8], 5.)
        .unwrap();
    assert!(other.prefix_step(&d).is_err());
    w.prefix_step(&d).unwrap();
    assert_eq!(d.wait().unwrap().results[7].tick, 11);
    assert!(other.commit(&d, 1).is_err());
    w.commit(&d, 7).unwrap();
    assert_eq!(w.world().state.tick, 2);
    assert!(w.commit(&d, 0).is_err());
}

#[test]
fn interrupted_at_identical_tick() {
    let mut w = empty();
    let d = w.predict(vec![vec![]], vec![vec![vec![]]], 5.).unwrap();
    w.prefix_step(&d).unwrap();
    d.wait().unwrap();
    w.pause(true);
    w.pause(false);
    assert!(w.commit(&d, 0).is_err());
    assert_eq!(w.world().state.tick, 1);
}
