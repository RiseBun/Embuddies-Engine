//! Keep a private model and mjData on each worker, always restoring before use.
use emb_physics::{MujocoRuntime, Snapshot};
use std::sync::mpsc::{channel, Sender};
use std::thread::{self, JoinHandle};

type ResultQ = Result<Vec<f64>, String>;
type Job = (Snapshot, Vec<Vec<f64>>, Sender<ResultQ>);

struct Worker {
    tx: Option<Sender<Job>>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    fn new(lib: String, path: String) -> Result<Self, String> {
        let (tx, rx) = channel::<Job>();
        let thread = thread::Builder::new()
            .spawn(move || {
                // The worker lives until the owning world drops the sender.
                let Some(first) = rx.recv().ok() else { return };
                let rt = match MujocoRuntime::load(lib) {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = first.2.send(Err(e));
                        return;
                    }
                };
                let mut sim = match rt.load_xml(path) {
                    Ok(sim) => sim,
                    Err(e) => {
                        let _ = first.2.send(Err(e));
                        return;
                    }
                };
                for (snap, sequence, reply) in std::iter::once(first).chain(rx) {
                    let outcome = (|| {
                        sim.restore(&snap)?;
                        for action in sequence {
                            sim.set_ctrl(&action)?;
                            sim.step();
                        }
                        Ok(sim.qpos())
                    })();
                    let _ = reply.send(outcome);
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            tx: Some(tx),
            thread: Some(thread),
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Default)]
pub struct BranchPool {
    workers: Vec<Worker>,
}

impl BranchPool {
    pub fn evaluate(
        &mut self,
        lib: &str,
        path: &str,
        snap: &Snapshot,
        actions: Vec<Vec<Vec<f64>>>,
    ) -> Result<Vec<Vec<f64>>, String> {
        if !(1..=64).contains(&actions.len()) {
            return Err("branch count outside 1..64".into());
        }
        while self.workers.len() < actions.len() {
            self.workers.push(Worker::new(lib.into(), path.into())?);
        }
        let mut replies = Vec::new();
        for (worker, seq) in self.workers.iter().zip(actions) {
            let (tx, rx) = channel();
            worker
                .tx
                .as_ref()
                .unwrap()
                .send((snap.clone(), seq, tx))
                .map_err(|_| "branch worker stopped")?;
            replies.push(rx);
        }
        let outcomes: Vec<ResultQ> = replies
            .into_iter()
            .map(|rx| {
                rx.recv()
                    .unwrap_or_else(|_| Err("branch worker failed".into()))
            })
            .collect();
        if outcomes.iter().any(Result::is_err) {
            self.workers.clear();
        }
        outcomes.into_iter().collect()
    }
}
