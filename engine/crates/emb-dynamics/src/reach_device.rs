//! Position-tracking task on the same GPU as the joint/contact solvers.
//! Kernel 1 prepares commands or selected resets. Kernel 2 validates and
//! scores candidate states before the host commits the entire batch.
use crate::{asm, DeviceLink};

#[inline(always)]
unsafe fn index() -> usize {
    let tid: u32;
    let block: u32;
    let size: u32;
    asm!("mov.u32 {}, %tid.x;",out(reg32)tid);
    asm!("mov.u32 {}, %ctaid.x;",out(reg32)block);
    asm!("mov.u32 {}, %ntid.x;",out(reg32)size);
    (block * size + tid) as usize
}
#[inline(always)]
unsafe fn reject(status: *mut u32, code: u32) {
    asm!("red.global.or.b32 [{0}], {1};",in(reg64)status,in(reg32)code,options(nostack));
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn prepare_reach(
    models: *const DeviceLink,
    current: *const f64,
    candidate: *mut f64,
    commands: *mut f64,
    home: *const f64,
    input: *const f32,
    goals: *const f32,
    next_goals: *mut f32,
    status: *mut u32,
    count: u32,
    dof: u32,
    stride: u32,
    reset: u32,
) {
    let i = index();
    if i >= count as usize {
        return;
    }
    let n = dof as usize;
    let row = input.add(i * (n + 1));
    let mask = *row.add(n);
    let reset_row = reset != 0 && mask == 1.;
    if reset != 0 {
        if mask != 1. && mask != 0. {
            reject(status, 1)
        }
        let k = i * stride as usize;
        let src = if reset_row { home } else { current };
        for j in 0..stride as usize {
            *candidate.add(k + j) = *src.add(k + j);
        }
    }
    for j in 0..n {
        let id = i * n + j;
        let action = *row.add(j);
        let valid = action.is_finite() && action.abs() <= 1.;
        if (reset == 0 || reset_row) && !valid {
            reject(status, 1);
        }
        let value = if valid { action } else { 0. };
        *next_goals.add(id) = if reset_row { value } else { *goals.add(id) };
        if reset == 0 {
            let [lo, hi] = (*models.add(id)).limits;
            *commands.add(i * 2 * n + j) = (lo + hi) * 0.5 + (hi - lo) * 0.5 * value as f64;
            *commands.add(i * 2 * n + n + j) = 0.;
        }
    }
    if stride as usize > 2 * n {
        *commands.add(count as usize * 2 * n + i) = 0.;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn score_reach(
    models: *const DeviceLink,
    candidate: *const f64,
    goals: *const f32,
    output: *mut f32,
    status: *mut u32,
    count: u32,
    dof: u32,
    stride: u32,
) {
    let i = index();
    if i >= count as usize {
        return;
    }
    let n = dof as usize;
    let state = candidate.add(i * stride as usize);
    for j in 0..stride as usize {
        if !(*state.add(j)).is_finite() {
            reject(status, 2);
            return;
        }
    }
    let out = output.add(i * (3 * n + 2));
    let mut penalty = 0f32;
    let mut ok = true;
    for j in 0..n {
        let id = i * n + j;
        let [lo, hi] = (*models.add(id)).limits;
        let scale = (hi - lo) * 0.5;
        let q = ((*state.add(j) - (lo + hi) * 0.5) / scale) as f32;
        let v = (*state.add(j + n) / scale * 0.1) as f32;
        let g = *goals.add(id);
        let (cost, hit) = crate::score_joint(q, v, g);
        penalty += cost;
        ok = ok && hit;
        *out.add(j) = q;
        *out.add(j + n) = v;
        *out.add(j + 2 * n) = g;
    }
    if !penalty.is_finite() {
        reject(status, 2);
        return;
    }
    *out.add(3 * n) = -penalty / n as f32;
    *out.add(3 * n + 1) = if ok { 1. } else { 0. };
}

// One warp per contact world. Validate the whole packed candidate, including
// free bodies and contact workspace, before exporting just the joint prefix.
// The launch uses a multiple of 32 threads; inactive warps exit as a unit.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gather_joints(
    candidate: *const f64,
    output: *mut f64,
    count: u32,
    dof: u32,
    stride: u32,
) {
    let thread = index();
    let world = thread / 32;
    if world >= count as usize {
        return;
    }
    let lane = thread % 32;
    let row = candidate.add(world * stride as usize);
    let mut bad = 0u32;
    let mut j = lane;
    while j < stride as usize {
        bad |= (!(*row.add(j)).is_finite()) as u32;
        j += 32;
    }
    let invalid: u32;
    asm!("{{ .reg .pred p, q; setp.ne.u32 p, {1}, 0; vote.sync.any.pred q, p, 0xffffffff; selp.u32 {0}, 1, 0, q; }}",
        out(reg32) invalid,in(reg32) bad,options(nostack));
    let width = 2 * dof as usize;
    let mut j = lane;
    while j < width {
        *output.add(world * width + j) = if invalid != 0 { f64::NAN } else { *row.add(j) };
        j += 32;
    }
}
