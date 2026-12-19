use std::{fs, process::Command};
#[test]
fn inspection_registers_depth_and_ids_without_python() {
    let tmp = std::env::temp_dir().join(format!("emb-inspect-{}", std::process::id()));
    fs::create_dir(&tmp).unwrap();
    fs::write(
        tmp.join("plate.obj"),
        b"v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nf 1 2 3 4\n",
    )
    .unwrap();
    let cmd = |dir: &str| {
        Command::new(env!("CARGO_BIN_EXE_emb"))
            .current_dir(&tmp)
            .env("EMB_PYTHON", tmp.join("missing"))
            .args([
                "capture",
                "plate.obj",
                dir,
                "--scale",
                "0.1",
                "--workers",
                "4",
            ])
            .output()
            .unwrap()
    };
    let r = cmd("frame");
    assert!(r.status.success(), "{:?}", r);
    let f = tmp.join("frame");
    let read = |name: &str| fs::read(f.join(name)).unwrap();
    let meta: serde_json::Value = serde_json::from_slice(&read("camera.json")).unwrap();
    let index = 240 * 640 + 320;
    let ids = read("ids.u16");
    let z = read("depth.f32");
    let n = read("normal.f32");
    let rgb = read("rgb.bmp");
    assert_eq!(&rgb[..2], b"BM");
    assert_eq!(rgb.len(), 54 + 640 * 480 * 3);
    assert_eq!(ids.len(), 640 * 480 * 2);
    assert_eq!(z.len(), 640 * 480 * 4);
    assert_eq!(n.len(), 640 * 480 * 12);
    assert_eq!(&ids[index * 2..index * 2 + 2], &[2, 0]);
    let float = |bytes: &[u8], k: usize| {
        f32::from_le_bytes(bytes[k * 4..k * 4 + 4].try_into().unwrap()) as f64
    };
    assert_eq!(float(&n, 3 * index + 2), 1.);
    let height = meta["origin"][2].as_f64().unwrap();
    assert!((height + float(&z, index) * (-0.6 - 0.8 * 0.5 / 670.)).abs() < 1e-6);
    assert!(!cmd("frame").status.success());
    assert_eq!(read("rgb.bmp"), rgb);
    fs::remove_dir_all(tmp).unwrap();
}
