mod capture;
mod mesh;
fn main() {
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
