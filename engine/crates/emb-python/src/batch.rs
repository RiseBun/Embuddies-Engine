use super::*;
use std::sync::mpsc::Receiver;
type Response = Receiver<Result<(Observation, Option<Snapshot>), String>>;

#[pyclass]
pub struct Batch {
    workers: Vec<Runtime>,
    init: Vec<Snapshot>,
    epochs: Vec<u64>,
    bounds: Vec<[f64; 2]>,
    failed: bool,
}

#[pymethods]
impl Batch {
    #[new]
    fn new(lib: String, paths: Vec<String>, dt: f64) -> PyResult<Self> {
        let err = PyValueError::new_err;
        if paths.is_empty() || paths.len() > 256 {
            return Err(err("batch outside 1..256"));
        }
        let mut workers = vec![];
        let mut init = vec![];
        let mut bounds = vec![];
        let rt = emb_physics::MujocoRuntime::load(&lib).map_err(PyValueError::new_err)?;
        let mut layout = None;
        for path in paths {
            let m = rt.load_xml(&path).map_err(PyValueError::new_err)?;
            let b = m.ctrl_limits();
            let key = (m.nq, m.nv, b.clone());
            if b.is_empty() || layout.as_ref().is_some_and(|x| x != &key) {
                return Err(err("incompatible batch"));
            }
            layout = Some(key);
            bounds = b;
            let w = Runtime::new(lib.clone(), path, dt).map_err(PyValueError::new_err)?;
            init.push(
                w.request(Command::Save)
                    .map_err(PyValueError::new_err)?
                    .1
                    .ok_or_else(|| err("no snapshot"))?,
            );
            workers.push(w);
        }
        Ok(Self {
            epochs: vec![0; workers.len()],
            workers,
            init,
            bounds,
            failed: false,
        })
    }
    fn reset(&mut self, py: Python<'_>, mask: Vec<bool>) -> PyResult<Vec<View>> {
        if mask.len() != self.workers.len() {
            return Err(PyValueError::new_err("mask length"));
        }
        let cmds = mask
            .into_iter()
            .enumerate()
            .map(|(i, reset)| {
                if reset {
                    Command::Restore(0, self.init[i].clone())
                } else {
                    Command::Read
                }
            })
            .collect();
        self.run(py, cmds)
    }
    fn step(&mut self, py: Python<'_>, ctrl: Vec<Vec<f64>>, repeat: u32) -> PyResult<Vec<View>> {
        if !(1..=1000).contains(&repeat)
            || ctrl.len() != self.workers.len()
            || ctrl.iter().any(|u| {
                u.len() != self.bounds.len()
                    || u.iter()
                        .zip(&self.bounds)
                        .any(|(v, [lo, hi])| !v.is_finite() || v < lo || v > hi)
            })
        {
            return Err(PyValueError::new_err("invalid command batch"));
        }
        let cmds = ctrl
            .into_iter()
            .zip(&self.epochs)
            .map(|(ctrl, &epoch)| {
                Command::Advance(
                    Action {
                        ctrl,
                        epoch,
                        until: u64::MAX,
                    },
                    repeat,
                )
            })
            .collect();
        self.run(py, cmds)
    }
    fn close(&mut self) {
        self.failed = true;
        self.workers.clear();
    }
}
impl Batch {
    fn run(&mut self, py: Python<'_>, cmds: Vec<Command>) -> PyResult<Vec<View>> {
        if self.failed {
            return Err(PyValueError::new_err("batch closed or interrupted"));
        }
        self.failed = true;
        let result: Result<Vec<View>, String> = py.allow_threads(|| {
            let pending: Vec<Response> = self
                .workers
                .iter()
                .zip(cmds)
                .map(|(w, c)| w.dispatch(c))
                .collect::<Result<_, _>>()?;
            pending
                .into_iter()
                .map(|rx| Ok(view(rx.recv().map_err(|e| e.to_string())??.0)))
                .collect()
        });
        let out = result.map_err(PyValueError::new_err)?;
        for (epoch, o) in self.epochs.iter_mut().zip(&out) {
            *epoch = o.1
        }
        self.failed = false;
        Ok(out)
    }
}
