mod capture;
mod edit;
mod mesh;
mod ppo;
mod simulate;
fn main() {
    if let Some(op) = std::env::args_os().nth(1).filter(|s| s == "ppo" || s == "rollout") {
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
    let status =
        std::process::Command::new(std::env::var("EMB_PYTHON").unwrap_or_else(|_| "python".into()))
            .args(["-m", "embuddies"])
            .args(std::env::args_os().skip(1))
            .status()
            .expect("start embuddies");
    std::process::exit(status.code().unwrap_or(1))
}
