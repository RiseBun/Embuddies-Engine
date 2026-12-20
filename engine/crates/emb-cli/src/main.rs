mod core2;
mod batch;
mod capture;
mod edit;
#[cfg(feature = "research")]
mod generate;
mod inertia;
mod mesh;
#[cfg(feature = "research")]
mod ppo;
mod simulate;
mod studio;
fn main() {
    let mut argv = std::env::args_os().skip(1);
    let first = argv.next();
    match first.as_deref().and_then(|s| s.to_str()) {
        Some("core2") => {
            if let Err(e) = core2::run() {
                eprintln!("emb core2: {e}");
                std::process::exit(2);
            }
            return;
        }
        Some("mjcf") => {
            if let Err(e) = mjcf(argv) {
                eprintln!("emb mjcf: {e}");
                std::process::exit(2)
            }
            return;
        }
        Some("inertia") => {
            if let Err(e) = inertia::run(argv) {
                eprintln!("{e}");
                std::process::exit(2)
            }
            return;
        }
        Some("--licenses") => {
            println!(
                "{}\n{}",
                include_str!("../../../../THIRD_PARTY.md"),
                include_str!("../../../../licenses/MuJoCo-3.3.1.txt")
            );
            return;
        }
        Some("-V" | "--version") => {
            println!(
                "Embuddies Engine {} (native Rust)",
                env!("CARGO_PKG_VERSION")
            );
            return;
        }
        Some("-h" | "--help") => {
            println!("Embuddies Engine / Native Rust\nRun with no arguments to open the built-in Studio. See --licenses for notices.\nemb desktop [--open] [--port N] [--cuda auto|N] [--cuda-physics N]\nemb studio SCENE.json [--open] [--actions FILE]\nCommands: core2 mjcf inertia simulate batch capture edit urdf urdf-normalize mesh mass");
            #[cfg(feature = "research")]
            println!("Research: episodes imitate ppo rollout assess (studio --policy DIR or --imitation DIR)");
            return;
        }
        Some("desktop") | None => {
            if first.as_ref().is_some_and(|f| f.to_str().is_none()) {
                eprintln!("Invalid command");
                std::process::exit(2);
            }
            let args = first
                .is_none()
                .then(|| std::ffi::OsString::from("--open"))
                .into_iter()
                .chain(argv);
            if let Err(e) = studio::desktop(args) {
                eprintln!("Embuddies Studio: {e}");
                std::process::exit(2)
            }
            return;
        }
        _ => {}
    }
    #[cfg(feature = "research")]
    if std::env::args_os().nth(1).is_some_and(|s| s == "assess") {
        if let Err(e) = ppo::assess(std::env::args_os().skip(2)) {
            eprintln!("emb assess: {e}");
            std::process::exit(2)
        }
        return;
    }
    if std::env::args_os().nth(1).is_some_and(|s| s == "batch") {
        if let Err(e) = batch::run(std::env::args_os().skip(2)) {
            eprintln!("emb batch: {e}");
            std::process::exit(2)
        }
        return;
    }
    if std::env::args_os().nth(1).is_some_and(|s| s == "studio") {
        if let Err(e) = studio::run(std::env::args_os().skip(2)) {
            eprintln!("emb studio: {e}");
            std::process::exit(2)
        }
        return;
    }
    #[cfg(feature = "research")]
    if std::env::args_os().nth(1).is_some_and(|s| s == "imitate") {
        if let Err(e) = generate::imitate::train(std::env::args_os().skip(2)) {
            eprintln!("emb imitate: {e}");
            std::process::exit(2)
        }
        return;
    }
    #[cfg(feature = "research")]
    if std::env::args_os().nth(1).is_some_and(|s| s == "episodes") {
        if let Err(e) = generate::run(std::env::args_os().skip(2)) {
            eprintln!("emb episodes: {e}");
            std::process::exit(2)
        }
        return;
    }
    if let Some(op) = std::env::args_os()
        .nth(1)
        .filter(|s| s == "urdf" || s == "urdf-normalize")
    {
        let result = (|| -> Result<(), String> {
            use std::io::Write;
            let mut args: Vec<_> = std::env::args_os().skip(2).collect();
            let proxy = op == "urdf" && args.len() == 3 && args[2] == "--collision-only";
            if proxy {
                args.pop();
            }
            let [input, output] = args.as_slice() else {
                return Err("usage: emb urdf ROBOT.urdf NEW_SCENE.json [--collision-only] or emb urdf-normalize ROBOT.urdf NEW.urdf".into());
            };
            let scene = if op == "urdf-normalize" {
                emb_world::urdf::link_frame_xml(input.as_ref())?
            } else {
                emb_world::urdf::load_options(input.as_ref(), !proxy)?
            };
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(output)
                .map_err(|e| e.to_string())?;
            file.write_all(scene.as_bytes()).map_err(|e| e.to_string())
        })();
        if let Err(e) = result {
            eprintln!("emb {}: {e}", op.to_string_lossy());
            std::process::exit(2)
        }
        return;
    }
    #[cfg(feature = "research")]
    if let Some(op) = std::env::args_os()
        .nth(1)
        .filter(|s| s == "ppo" || s == "rollout")
    {
        if let Err(message) = ppo::run(std::env::args_os().skip(2), op == "rollout") {
            eprintln!("emb {}: {message}", op.to_string_lossy());
            std::process::exit(2);
        }
        return;
    }
    if std::env::args_os().nth(1).is_some_and(|s| s == "edit") {
        if let Err(message) = edit::run(std::env::args_os().skip(2)) {
            eprintln!("emb edit: {message}");
            std::process::exit(2);
        }
        return;
    }
    if std::env::args_os().nth(1).is_some_and(|s| s == "simulate") {
        if let Err(message) = simulate::run(std::env::args_os().skip(2)) {
            eprintln!("emb simulate: {message}");
            std::process::exit(2);
        }
        return;
    }
    if std::env::args_os().nth(1).is_some_and(|s| s == "mass") {
        let mut args = std::env::args_os().skip(2);
        let result = (|| -> Result<(), String> {
            let file = args
                .next()
                .filter(|_| args.next().is_none())
                .ok_or("usage: emb mass BODY.json")?;
            let raw = std::fs::read(file).map_err(|e| e.to_string())?;
            let (mass, center, tensor) = emb_geometry::mass::from_json(&raw)?;
            println!(
                "{}",
                serde_json::json!({"mass_kg":mass, "center_m":center, "inertia_kg_m2":tensor})
            );
            Ok(())
        })();
        if let Err(message) = result {
            eprintln!("emb mass: {message}");
            std::process::exit(2);
        }
        return;
    }
    if std::env::args_os().nth(1).is_some_and(|s| s == "capture") {
        if let Err(message) = capture::run(std::env::args_os().skip(2)) {
            eprintln!("emb capture: {message}");
            std::process::exit(2)
        }
        return;
    }
    if std::env::args_os().nth(1).is_some_and(|s| s == "mesh") {
        if let Err(message) = mesh::run(std::env::args_os().skip(2)) {
            eprintln!("emb mesh: {message}");
            std::process::exit(2)
        }
        return;
    }
    eprintln!("Unknown native command. Run emb --help for the built-in commands.");
    std::process::exit(2)
}

fn mjcf(
    mut args: impl Iterator<Item = std::ffi::OsString>,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;
    let usage = "emb mjcf MODEL.xml [NEW_SCENE.json]";
    let path = args.next().ok_or(usage)?;
    if path == "--help" {
        println!("{usage}");
        return Ok(());
    }
    let output = args.next();
    if args.next().is_some() {
        return Err(usage.into());
    }
    let raw = emb_world::mjcf::from_file(std::path::Path::new(&path))?;
    let doc: serde_json::Value = serde_json::from_str(&raw)?;
    for warning in doc["mjcf"]["warnings"].as_array().unwrap() {
        eprintln!("MJCF: {warning}")
    }
    if let Some(out) = output {
        let mut f = std::fs::File::create_new(out)?;
        f.write_all(raw.as_bytes())?;
    } else {
        println!("{raw}")
    }
    Ok(())
}
