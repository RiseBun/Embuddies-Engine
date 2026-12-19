fn main() {
    let status =
        std::process::Command::new(std::env::var("EMB_PYTHON").unwrap_or_else(|_| "python".into()))
            .args(["-m", "embuddies"])
            .args(std::env::args_os().skip(1))
            .status()
            .expect("start embuddies");
    std::process::exit(status.code().unwrap_or(1))
}
