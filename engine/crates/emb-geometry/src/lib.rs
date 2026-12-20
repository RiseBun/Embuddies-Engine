//! Procedural geometry & Sculta-to-MuJoCo bridge for embuddies Engine.
//! Invokes the standalone Sculta CLI binary via subprocess (preserving strict
//! GPL process isolation) and compiles watertight meshes into MuJoCo MJCF scenes.

pub mod asset;
pub mod hull;
pub mod mass;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone)]
pub struct MugSpec {
    pub radius_m: f64,
    pub height_m: f64,
    pub wall_thickness_m: f64,
    pub handle_rx_m: f64,
    pub handle_rz_m: f64,
    pub handle_tube_r_m: f64,
    pub density_kg_m3: f64,
}

impl Default for MugSpec {
    fn default() -> Self {
        Self {
            radius_m: 0.042,
            height_m: 0.110,
            wall_thickness_m: 0.004,
            handle_rx_m: 0.024,
            handle_rz_m: 0.032,
            handle_tube_r_m: 0.0065,
            density_kg_m3: 2400.0, // ceramic
        }
    }
}

#[derive(Debug, Clone)]
pub struct GeneratedAsset {
    pub script_path: PathBuf,
    pub obj_path: PathBuf,
    pub glb_path: PathBuf,
    pub mjcf_path: PathBuf,
    pub estimated_mass_kg: f64,
}

pub fn generate_sculta_mug_for_mujoco(
    sculta_bin: &Path,
    out_dir: &Path,
    spec: &MugSpec,
    panda_xml: &Path,
) -> Result<GeneratedAsset, String> {
    let r = spec.radius_m;
    let t = spec.wall_thickness_m;
    let h = spec.height_m;
    if [
        r,
        t,
        h,
        spec.handle_rx_m,
        spec.handle_rz_m,
        spec.handle_tube_r_m,
        spec.density_kg_m3,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x <= 0.)
        || t >= r
        || t >= h
        || spec.handle_rz_m + spec.handle_tube_r_m >= h / 2.
    {
        return Err("invalid mug dimensions".into());
    }
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let script_path = out_dir.join("mug.sculta");
    let obj_path = out_dir.join("mug.obj");
    let glb_path = out_dir.join("mug.glb");
    let mjcf_path = out_dir.join("panda_sculta_mug.xml");

    let sculta_src = format!(
        "units(\"m\")\n\
         body = cyl({r}, {h}, segs=40, z0=0.0) | shell({t}, open_top=true)\n\
         handle = arc_tube(center=({cx}, 0.0, {cz}), rx={hrx}, rz={hrz}, start=-82, end=82, r={htr})\n\
         mug = body | add(handle) | mat(\"ceramic\", color=(0.88, 0.85, 0.80), roughness=0.25) | smooth(35)\n",
        r = spec.radius_m,
        h = spec.height_m,
        t = spec.wall_thickness_m,
        cx = spec.radius_m - 0.002,
        cz = spec.height_m * 0.5,
        hrx = spec.handle_rx_m,
        hrz = spec.handle_rz_m,
        htr = spec.handle_tube_r_m,
    );
    fs::write(&script_path, sculta_src).map_err(|e| e.to_string())?;

    let out = Command::new(sculta_bin)
        .args(["eval", "--strict", "--critique", "--json", "--out"])
        .arg(format!("{},{}", obj_path.display(), glb_path.display()))
        .arg(&script_path)
        .output()
        .map_err(|e| format!("failed to run sculta: {e}"))?;

    if !out.status.success() {
        return Err(format!(
            "sculta failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    // Approximate hollow ceramic mug mass from dimensions
    let approx_vol = std::f64::consts::PI
        * (spec.radius_m.powi(2) - (spec.radius_m - spec.wall_thickness_m).powi(2))
        * spec.height_m
        + 0.000015;
    let mass_kg = (approx_vol * spec.density_kg_m3).clamp(0.15, 0.65);

    let obj = fs::read_to_string(&obj_path).map_err(|e| e.to_string())?;
    let mut vertices = 0;
    for line in obj.lines().filter_map(|l| l.strip_prefix("v ")) {
        let point: Vec<_> = line
            .split_whitespace()
            .take(3)
            .filter_map(|s| s.parse::<f64>().ok())
            .collect();
        if point.len() != 3 || point.iter().any(|v| !v.is_finite()) {
            return Err("invalid OBJ".into());
        }
        vertices += 1;
    }
    if vertices < 4 || !obj.lines().any(|l| l.starts_with("f ")) {
        return Err("empty OBJ".into());
    }
    let path = panda_xml.canonicalize().map_err(|e| e.to_string())?;
    let robot = fs::read_to_string(&path).map_err(|e| e.to_string())?;
    if !robot.contains("<worldbody>") || !robot.contains("</asset>") || !robot.contains("link7") {
        return Err("expected robosuite Panda robot.xml".into());
    }
    let escape = |p: &Path| {
        p.to_string_lossy()
            .replace('&', "&amp;")
            .replace('"', "&quot;")
    };
    let meshes = escape(path.parent().unwrap());
    let mjcf = robot
        .replace(r#"file=""#, &format!(r#"file="{meshes}/"#))
        .replacen(
            "</asset>",
            r#"<mesh name="mug_visual" file="mug.obj"/></asset>"#,
            1,
        );
    let mut parts = format!(
        r#"<geom type="cylinder" size="{r} {}" pos="0 0 {}"/>"#,
        t / 2.,
        t / 2.
    );
    for i in 0..24 {
        let a = i as f64 * std::f64::consts::TAU / 24.;
        let d = r - t / 2.;
        parts.push_str(&format!(
            r#"<geom type="box" pos="{} {} {}" euler="0 0 {a}" size="{} {} {}"/>"#,
            d * a.cos(),
            d * a.sin(),
            (h + t) / 2.,
            t / 2.,
            r * (std::f64::consts::PI / 24.).tan(),
            (h - t) / 2.
        ));
    }
    let point = |i: i32| {
        let a = (-82. + 164. * i as f64 / 12.).to_radians();
        format!(
            "{} 0 {}",
            r - 0.002 + spec.handle_rx_m * a.cos(),
            h / 2. + spec.handle_rz_m * a.sin()
        )
    };
    for i in 0..12 {
        parts.push_str(&format!(
            r#"<geom type="capsule" fromto="{} {}" size="{}"/>"#,
            point(i),
            point(i + 1),
            spec.handle_tube_r_m
        ));
    }
    let parts = parts.replace(
        "<geom ",
        &format!(r#"<geom rgba="0 0 0 0" density="{}" "#, spec.density_kg_m3),
    );
    let mjcf = mjcf.replacen(
        "<worldbody>",
        &format!(
            r#"<worldbody>
        <geom name="table" type="box" pos="0.45 0 -0.025" size="0.35 0.5 0.025"/>
        <body name="mug" pos="0.45 0 0.002"><freejoint/>
        <geom type="mesh" mesh="mug_visual" contype="0" conaffinity="0" mass="0"/>
        {parts}</body>"#
        ),
        1,
    );
    fs::write(&mjcf_path, mjcf).map_err(|e| e.to_string())?;

    Ok(GeneratedAsset {
        script_path,
        obj_path,
        glb_path,
        mjcf_path,
        estimated_mass_kg: mass_kg,
    })
}
pub mod sweep;

pub mod solid;

pub mod partition;
pub mod recipe;
