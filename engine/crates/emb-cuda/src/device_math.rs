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
