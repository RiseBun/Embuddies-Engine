use emb_geometry::{
    asset::{decode, encode},
    hull::hull,
    solid::{moments, primitive},
};
#[test]
fn mesh_io_preserves_volume_and_reflections() {
    for kind in ["box", "sphere", "cylinder"] {
        let mesh = primitive(kind, [1.; 3]).unwrap();
        let vol = moments(mesh.clone()).unwrap().0;
        for fmt in ["stl", "obj"] {
            let data = encode(mesh.clone(), fmt).unwrap();
            let back = decode(&data, fmt, [-1., 2., 3.], false, None).unwrap();
            assert!((moments(back).unwrap().0 - 6. * vol).abs() < 1e-6)
        }
    }
}
#[test]
fn hull_is_stable_with_noise_and_duplicates() {
    let (mut points, _) = primitive("box", [2.; 3]).unwrap();
    let original = hull(points.clone()).unwrap();
    points.extend([[0.; 3], [-1.; 3], [0., 1., 0.], [0.9, 0.8, 0.7]]);
    points.reverse();
    assert_eq!(original, hull(points).unwrap());
    assert_eq!(original.0.len(), 8);
    assert_eq!(original.1.len(), 12);
    assert!((moments(original).unwrap().0 - 8.).abs() < 1e-12);
    assert!(hull(vec![[0.; 3], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]).is_err())
}
#[test]
fn checked_obj_indices_and_concave_caps() {
    // An L-section, two concave polygons, six quads. Local files are never opened.
    let obj=b"mtllib unused.mtl\nv 0 0 0\nv 2 0 0\nv 2 1 0\nv 1 1 0\nv 1 2 0\nv 0 2 0\nv 0 0 1\nv 2 0 1\nv 2 1 1\nv 1 1 1\nv 1 2 1\nv 0 2 1\nf 6 5 4 3 2 1\nf -6 -5 -4 -3 -2 -1\nf 1 2 8 7\nf 2 3 9 8\nf 3 4 10 9\nf 4 5 11 10\nf 5 6 12 11\nf 6 1 7 12\n";
    let mesh = decode(obj, "obj", [1.; 3], false, None).unwrap();
    assert!((moments(mesh).unwrap().0 - 3.).abs() < 1e-12);
    let convex = decode(obj, "obj", [1.; 3], true, None).unwrap();
    assert!((moments(convex).unwrap().0 - 3.5).abs() < 1e-12);
    for malformed in [
        "v 0 0 0\nf 1 1 -2",
        "v NaN 0 0",
        "call x.obj",
        "v 0 0 0\nf 0 0 0",
    ] {
        assert!(decode(malformed.as_bytes(), "obj", [1.; 3], false, None).is_err())
    }
}
#[test]
fn ascii_stl_and_truncation() {
    let (v, t) = primitive("box", [1.; 3]).unwrap();
    let mut text = String::from("solid box\n");
    for tri in t {
        text.push_str("facet normal 0 0 0\nouter loop\n");
        for i in tri {
            let [x, y, z] = v[i];
            text.push_str(&format!("vertex {x} {y} {z}\n"))
        }
        text.push_str("endloop\nendfacet\n")
    }
    assert!(decode(text.as_bytes(), "stl", [1.; 3], false, None).is_err());
    text.push_str("endsolid box");
    let mesh = decode(text.as_bytes(), "stl", [1.; 3], false, Some(0.12)).unwrap();
    assert_eq!(mesh.0.len(), 8);
    assert!((moments(mesh.clone()).unwrap().0 - 0.12f64.powi(3)).abs() < 1e-12);
    let mut data = encode(mesh, "stl").unwrap();
    data.pop();
    assert!(decode(&data, "stl", [1.; 3], false, None).is_err())
}
