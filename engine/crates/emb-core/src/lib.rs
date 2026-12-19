use std::sync::atomic::{AtomicU64, Ordering};
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub type Tick = u64;
pub type EntityId = usize;
pub type Error = String;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorldId(pub u64);
impl WorldId {
    pub fn allocate() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}
