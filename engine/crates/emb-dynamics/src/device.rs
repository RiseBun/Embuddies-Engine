//! Independent fixed-base systems. One CUDA thread owns all writes for a world.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
use core::arch::asm;
include!("equations.rs");
include!("tracking.rs");
include!("device_link.rs");
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { asm!("trap;", options(noreturn)) }
}
fn root64(x: f64) -> f64 {
    let y: f64;
    unsafe {
        asm!("sqrt.rn.f64 {0}, {1};",out(reg64)y,in(reg64)x,options(pure,nomem,nostack));
    }
    y
}
// Cody-Waite reduction to +/-pi/4 for bounded joint angles. Taylor through
// x^19 and x^20. No CUDA math runtime or fast-math approximation required.
fn trig(x: f64) -> (f64, f64) {
    let k = (x * core::f64::consts::FRAC_2_PI + 0.5_f64.copysign(x)) as i32;
    let t = k as f64;
    let a = (x - t * 1.5707963267341256) - t * 6.077100506506192e-11;
    let z = -a * a;
    let (mut s, mut c) = (1., 1.);
    for j in (1..=10).rev() {
        let i = (2 * j) as f64;
        s = 1. + s * z / (i * (i + 1.));
        c = 1. + c * z / (i * (i - 1.));
    }
    let s = a * s;
    match k & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}
/// Host validates sizes and topology. Input and candidate states are disjoint.
/// State is [world, q/v, joint], actions [world, target/effort, joint].
#[no_mangle]
pub unsafe extern "ptx-kernel" fn advance(
    models: *const DeviceLink,
    current: *const f64,
    candidate: *mut f64,
    commands: *const f64,
    count: u32,
    n: u32,
    steps: u32,
    dt: f64,
) {
    let tid: u32;
    let block: u32;
    let size: u32;
    asm!("mov.u32 {}, %tid.x;",out(reg32) tid);
    asm!("mov.u32 {}, %ctaid.x;",out(reg32) block);
    asm!("mov.u32 {}, %ntid.x;",out(reg32) size);
    let i = block * size + tid;
    if i >= count {
        return;
    }
    let n = n as usize;
    if n == 0 || n > GPU_LIMIT {
        return;
    }
    let base = i as usize * n;
    let models = models.add(base);
    let mut links = [(*models).decode(); GPU_LIMIT];
    for j in 1..n {
        links[j] = (*models.add(j)).decode();
    }
    let equations = Equations {
        pattern: &MassPattern::new(&links[..n]),
        links: &links[..n],
        gravity: [0., 0., -9.81],
        dt,
    };
    let mut frames = [equations.root(); GPU_LIMIT];
    let mut m = [0.; GPU_LIMIT * (GPU_LIMIT + 1) / 2];
    let mut b = [0.; GPU_LIMIT];
    let mut q = [0.; GPU_LIMIT];
    let mut v = [0.; GPU_LIMIT];
    for j in 0..n {
        q[j] = *current.add(base * 2 + j);
        v[j] = *current.add(base * 2 + n + j);
    }
    let u = core::slice::from_raw_parts(commands.add(2 * base), n);
    let effort = core::slice::from_raw_parts(commands.add(2 * base + n), n);
    for _ in 0..steps {
        if equations
            .velocity(
                &q[..n],
                &mut v[..n],
                u,
                Some(effort),
                &mut frames[..n],
                &mut m[..equations.pattern.words],
                &mut b[..n],
            )
            .is_err()
            || equations
                .position(
                    &mut q[..n],
                    &mut v[..n],
                    &mut frames[..n],
                    &mut m[..equations.pattern.words],
                    &mut b[..n],
                    u,
                    Some(effort),
                )
                .is_err()
        {
            *candidate.add(2 * base) = f64::NAN;
            return;
        }
    }
    for j in 0..n {
        *candidate.add(2 * base + j) = q[j];
        *candidate.add(2 * base + n + j) = v[j];
    }
}

#[macro_use]
mod fixed;
use fixed::*;
#[cfg(research)]
mod actor_device;
#[cfg(research)]
mod bridge_device;
mod collision;
mod contact;
mod convex;
#[path = "camera/kernel.rs"]
mod imaging;
#[cfg(research)]
mod learn_device;
mod reach_device;
