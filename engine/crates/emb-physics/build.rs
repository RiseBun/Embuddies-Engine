use std::{env, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=src/abi.c");
    println!("cargo:rerun-if-env-changed=MUJOCO_INCLUDE");
    let include=env::var("MUJOCO_INCLUDE").unwrap_or_else(|_| {
let out=Command::new("python").args(["-c","import importlib.util,pathlib;print(pathlib.Path(importlib.util.find_spec('mujoco').origin).parent/'include')"]).output().unwrap();
assert!(out.status.success(),"install mujoco==3.3.1 or set MUJOCO_INCLUDE");
String::from_utf8(out.stdout).unwrap()
});
    cc::Build::new()
        .std("c11")
        .include(include.trim())
        .file("src/abi.c")
        .compile("embabi");
}
