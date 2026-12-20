//! Fixed controls captured from three failures in native PPO rollouts, seed 7.
//! The previous solver exhausted its 16-impact budget on all three, and even
//! with the impact check bypassed the second needed >272 subdivisions.
use emb_world::{native::coordinates, scene};

#[test]
fn spinning_load_does_not_exhaust_linear_casts() {
    let cases: Vec<Vec<[f64; 3]>> =
        serde_json::from_str(include_str!("rotating-contact.json")).unwrap();
    assert_eq!(cases.len(), 3);
    for seq in cases {
        let mut fine = scene::compile(include_bytes!("../../../../examples/transfer.json"))
            .unwrap()
            .world;
        let mut chunked = fine.clone();
        let mut contacts = 0;
        let mut peak = 0f64;
        for u in seq {
            chunked.advance(&u, 10).unwrap();
            for _ in 0..10 {
                fine.advance(&u, 1).unwrap();
                let (q, v) = coordinates(&fine);
                assert!(q.iter().chain(&v).all(|x| x.is_finite()));
                assert!((q[6..10].iter().map(|x| x * x).sum::<f64>() - 1.).abs() < 1e-10);
                peak = v[6..].iter().fold(peak, |m, x| m.max(x.abs()));
                contacts += fine.contacts.len();
                for hit in &fine.contacts {
                    assert!(hit.impulse.iter().all(|x| x.is_finite()));
                }
            }
            assert_eq!(coordinates(&fine), coordinates(&chunked));
            assert_eq!(fine.state.tick, chunked.state.tick);
        }
        assert!(
            contacts > 0 && peak > 30.,
            "expected fast rotational contact"
        );
    }
}
