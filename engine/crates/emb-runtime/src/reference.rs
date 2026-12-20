use emb_agent::{Command, Observation};
use emb_world::{MujocoRuntime, Snapshot, World};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::thread::{spawn, JoinHandle};
type Reply = Result<(Observation, Option<Snapshot>), String>;
pub struct Runtime {
    tx: SyncSender<(Command, SyncSender<Reply>)>,
    worker: Option<JoinHandle<()>>,
    pub id: u64,
}
impl Runtime {
    pub fn new(lib: String, path: String, dt: f64) -> Result<Self, String> {
        let (tx, rx) = sync_channel::<(Command, SyncSender<Reply>)>(64);
        let (ready, start) = sync_channel(1);
        let worker = spawn(move || {
            let rt = match MujocoRuntime::load(lib) {
                Ok(r) => r,
                Err(e) => {
                    let _ = ready.send(Err(e));
                    return;
                }
            };
            let mut world = match World::load(&rt, &path, dt) {
                Ok(w) => w,
                Err(e) => {
                    let _ = ready.send(Err(e));
                    return;
                }
            };
            let _ = ready.send(Ok(world.id.0));
            while let Ok((c, response)) = rx.recv() {
                if matches!(c, Command::Close) {
                    break;
                }
                let _ = response.send(world.apply(c));
            }
        });
        let id = start.recv().map_err(|e| e.to_string())??;
        Ok(Self {
            tx,
            worker: Some(worker),
            id,
        })
    }
    pub fn request(&self, c: Command) -> Reply {
        self.dispatch(c)?
            .recv()
            .map_err(|_| "world worker exited")?
    }
    pub fn dispatch(&self, c: Command) -> Result<std::sync::mpsc::Receiver<Reply>, String> {
        let (tx, rx) = sync_channel(1);
        self.tx.send((c, tx)).map_err(|_| "world closed")?;
        Ok(rx)
    }
    pub fn close(&mut self) {
        if let Some(w) = self.worker.take() {
            let _ = self.tx.send((Command::Close, sync_channel(1).0));
            let _ = w.join();
        }
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        self.close()
    }
}
