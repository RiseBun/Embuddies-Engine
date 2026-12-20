//! Standalone Core 2 CUDA entry point, independent of the legacy device module.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
use core::arch::asm;
include!("device_math.rs");
// One independent Core 2 world per lane. Commands and states are time-major.
// Chunking never reinitializes a lane. A poisoned state propagates to the host.
#[path = "../../emb-core2/src/step/packed.rs"]
mod packed;
#[no_mangle]
pub unsafe extern "ptx-kernel" fn core2_rollout(
    model: *const packed::Packed,
    states: *mut f64,
    commands: *const f64,
    worlds: u32,
    start: u32,
    end: u32,
) {
    let tid: u32;
    let block: u32;
    let size: u32;
    asm!("mov.u32 {}, %tid.x;",out(reg32) tid);
    asm!("mov.u32 {}, %ctaid.x;",out(reg32) block);
    asm!("mov.u32 {}, %ntid.x;",out(reg32) size);
    let i = block * size + tid;
    if i >= worlds {
        return;
    }
    let m = &*model;
    let (n, u) = m.dims();
    for t in start..end {
        let lane = (t * worlds + i) as usize;
        let dest = states.add((lane + worlds as usize) * 2 * n);
        for k in 0..2 * n {
            *dest.add(k) = *states.add(lane * 2 * n + k)
        }
        let state = core::slice::from_raw_parts_mut(dest, 2 * n);
        let action = core::slice::from_raw_parts(commands.add(lane * (n + u)), n + u);
        if !m.step(state, action) {
            state[0] = f64::NAN
        }
    }
}
