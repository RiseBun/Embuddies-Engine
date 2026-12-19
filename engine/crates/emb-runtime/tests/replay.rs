use emb_agent::{Action, Command};
use emb_runtime::Runtime;

#[test]
fn clock_restore_and_invalidation() {
    let lib = std::env::var("MUJOCO_LIB").unwrap_or_else(|_|{
let output=std::process::Command::new("python").args(["-c","import importlib.util,pathlib,os; print(pathlib.Path(importlib.util.find_spec('mujoco').origin).parent/('mujoco.dll' if os.name=='nt' else 'libmujoco.so.3.3.1'))"]).output().unwrap();
String::from_utf8(output.stdout).unwrap().trim().to_owned()
});
    let path = std::env::temp_dir().join(format!("emb-{}.xml", std::process::id()));
    std::fs::write(&path,r#"<mujoco><worldbody><body><joint name="j"/><geom type="box" size=".1 .1 .1"/></body></worldbody><actuator><motor joint="j"/></actuator></mujoco>"#).unwrap();
    let mut worker = Runtime::new(lib, path.display().to_string(), 0.002).unwrap();
    let (_, state) = worker.request(Command::Save).unwrap();
    let state = state.unwrap();
    let step = |epoch| {
        Command::Step(Action {
            ctrl: vec![1.],
            epoch,
            until: 499,
        })
    };
    for _ in 0..500 {
        worker.request(step(0)).unwrap();
    }
    let end = worker.request(Command::Save).unwrap().1.unwrap();
    assert!(worker.request(step(0)).is_err());
    let mut bad = state.clone();
    bad.state.pop();
    assert!(worker.request(Command::Restore(0, bad)).is_err());
    worker.request(Command::Restore(0, state)).unwrap();
    assert!(worker.request(step(0)).is_err());
    for _ in 0..500 {
        worker.request(step(1)).unwrap();
    }
    assert_eq!(worker.request(Command::Save).unwrap().1.unwrap(), end);
    worker.close();
    assert!(worker.request(Command::Read).is_err());
    std::fs::remove_file(path).unwrap();
}
