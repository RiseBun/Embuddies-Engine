//! Standalone asset inspection with calibrated, registered sensor planes.
use emb_dynamics::{
    camera::{
        visual::{Rig, Surface},
        Camera,
    },
    contact::{Body, World},
    Model,
};
use serde_json::json;
use std::{ffi::OsString, fs, io::Read, path::Path};
type V = [f64; 3];
const WIDTH: usize = 640;
const HEIGHT: usize = 480;
const HELP:&str="emb capture INPUT.obj|INPUT.stl NEW_FOLDER [--scale METRES_PER_UNIT] [--workers 1..32] [--finish steel|coat|satin|polymer]
Write RGB BMP, little-endian depth (f32 metres), part IDs (u16), world normals (3xf32) and camera.json. Z up, asset ID 2, support plane ID 1.";
// Bottom-up, 24-bit BGR. Three bytes per pixel at this width need no row padding.
fn bmp(rgb: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 54];
    out[..2].copy_from_slice(b"BM");
    for (start, v) in [
        (2, rgb.len() + 54),
        (10, 54),
        (14, 40),
        (18, WIDTH),
        (22, HEIGHT),
        (34, rgb.len()),
    ] {
        out[start..start + 4].copy_from_slice(&(v as u32).to_le_bytes());
    }
    out[26] = 1;
    out[28] = 24;
    for row in rgb.chunks_exact(WIDTH * 3).rev() {
        for b in row.chunks_exact(3) {
            out.extend([b[2], b[1], b[0]]);
        }
    }
    out
}
pub fn run(mut args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn std::error::Error>> {
    let input = args.next().ok_or(HELP)?;
    if input == "--help" || input == "-h" {
        println!("{HELP}");
        return Ok(());
    }
    let out = args.next().ok_or(HELP)?;
    let mut scale = 1f64;
    let mut workers = 4usize;
    let mut finish = "coat".to_owned();
    while let Some(k) = args.next() {
        let val = args.next().ok_or(HELP)?.into_string().map_err(|_| HELP)?;
        match k.to_str() {
            Some("--scale") => scale = val.parse()?,
            Some("--workers") => workers = val.parse()?,
            Some("--finish") => finish = val,
            _ => return Err(HELP.into()),
        }
    }
    if !scale.is_finite() || scale <= 0. || !(1..=32).contains(&workers) {
        return Err(HELP.into());
    }
    let mr = match finish.as_str() {
        "steel" => [0.91, 0.22],
        "satin" => [0.72, 0.42],
        "coat" => [0.28, 0.29],
        "polymer" => [0.04, 0.64],
        _ => return Err(HELP.into()),
    };
    let path = Path::new(&input);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .ok_or(HELP)?
        .to_ascii_lowercase();
    let mut raw = vec![];
    fs::File::open(path)?
        .take(32 * 1024 * 1024 + 1)
        .read_to_end(&mut raw)?;
    let (vertices, faces) =
        emb_geometry::asset::visual(&raw, &ext, [scale; 3], [1., 0., 0., 0.], [0.; 3])?;
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &vertices {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let center: V = std::array::from_fn(|i| (lo[i] + hi[i]) * 0.5);
    let r = ((0..3).map(|i| (hi[i] - lo[i]).powi(2)).sum::<f64>()).sqrt() * 0.5;
    if !(1e-5..=1e4).contains(&r) {
        return Err("empty or out-of-range asset; check scale".into());
    }
    let rig = Rig::new(
        vec![],
        vec![Surface {
            link: None,
            vertices,
            faces,
        }],
    )?;
    let floor = Body {
        link: None,
        sphere: false,
        hull: None,
        inertial: None,
        half: [4. * r, 4. * r, 0.1 * r],
        mass: 0.,
        friction: 0.7,
        // Separate coplanar support and open sheets to avoid ambiguous IDs.
        p: [center[0], center[1], lo[2] - 0.100001 * r],
        quat: [1., 0., 0., 0.],
        v: [0.; 3],
        w: [0.; 3],
    };
    let world = World::new(Model::new(vec![], 0.001, [0., 0., -9.81])?, vec![floor])?;
    let axes = [[0.8, 0.6, 0.], [0.36, -0.48, -0.8], [-0.48, 0.64, -0.6]];
    let origin: V = std::array::from_fn(|i| center[i] - axes[2][i] * 3.3 * r);
    let intrinsics = [670., 670., 319.5, 239.5];
    let camera = Camera {
        width: WIDTH,
        height: HEIGHT,
        intrinsics,
        origin,
        axes,
    };
    let image = camera.capture(
        &world,
        &[[0.28, 0.31, 0.35], [0.75, 0.78, 0.82]],
        Some(&[[0.04, 0.66], mr]),
        workers,
        4,
        Some(&rig),
    )?;
    let pixels = image.ids.chunks_exact(2).filter(|x| x == &[2, 0]).count();
    if pixels == 0 {
        return Err("asset is not visible from the inspection camera".into());
    }
    let meta = json!({"width":WIDTH,"height":HEIGHT,"origin":origin,"axes":axes,"intrinsics":intrinsics,
 "axes_order":["right","down","forward"],"intrinsics_order":["fx","fy","cx","cy"],
 "order":"row-major top-left, little endian","finish":finish,"scale":scale,
 "depth":"optical Z in metres; 0 = background","labels":["background","support","asset"],"asset_pixels":pixels});
    let dir = Path::new(&out);
    fs::create_dir(dir)?;
    // Write metadata last so consumers can ignore incomplete captures.
    fs::write(dir.join("rgb.bmp"), bmp(&image.rgb))?;
    fs::write(dir.join("depth.f32"), image.depth)?;
    fs::write(dir.join("ids.u16"), image.ids)?;
    fs::write(dir.join("normal.f32"), image.normals)?;
    fs::write(dir.join("camera.json"), serde_json::to_vec_pretty(&meta)?)?;
    println!("{meta}");
    Ok(())
}
