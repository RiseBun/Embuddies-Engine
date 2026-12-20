//! Four ordered CUDA dispatches per step. No cross-warp dependencies within
//! a dispatch. Each hidden layer computes one output neuron per thread.
use crate::asm;

#[inline(always)]
pub(crate) fn tanh(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    if x.abs() >= 20. {
        return 1f64.copysign(x);
    }
    // Expand at |x/128| < 0.157, then apply seven double-angle identities.
    let a = x / 128.;
    let b = a * a;
    let mut t = 6404582. / 10854718875.;
    t = -929569. / 638512875. + b * t;
    t = 21844. / 6081075. + b * t;
    t = -1382. / 155925. + b * t;
    t = 62. / 2835. + b * t;
    t = -17. / 315. + b * t;
    t = 2. / 15. + b * t;
    t = -1. / 3. + b * t;
    t = a * (1. + b * t);
    for _ in 0..7 {
        t = 2. * t / (1. + t * t);
    }
    t
}

#[inline(always)]
unsafe fn dense(w: *const f64, x: *const f64, inputs: usize, outputs: usize, j: usize) -> f64 {
    let mut v = *w.add(inputs * outputs + j);
    for k in 0..inputs {
        v += *x.add(k) * *w.add(k * outputs + j);
    }
    v
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn actor_step(
    state: *const f64,
    commands: *mut f64,
    params: *const f64,
    history: *mut f64,
    scratch: *mut f64,
    count: u32,
    dof: u32,
    stride: u32,
    tick: u32,
    std: f64,
    phase: u32,
    residual: u32,
) {
    let thread: u32;
    let block: u32;
    asm!("mov.u32 {}, %tid.x;",out(reg32)thread);
    asm!("mov.u32 {}, %ctaid.x;",out(reg32)block);
    let (d, n, s, t) = (dof as usize, count as usize, stride as usize, tick as usize);
    let hidden = phase == 1 || phase == 2;
    let i = if hidden {
        block as usize
    } else {
        (block * 128 + thread) as usize
    };
    if i >= n {
        return;
    }
    let row = history.add((t * n + i) * (5 * d + 3));
    let crit = params.add((3 * d + 1) * 64 + 65 * (64 + d));
    let center = if std > 0. {
        crit.add((3 * d + 1) * 64 + 65 * 65)
    } else {
        crit
    };
    let scale = center.add(d);
    let goal = scale.add(d);
    let gain = goal.add(n * d);
    let bias = gain.add(n * d);
    let tmp = scratch.add(256 * i);
    if phase == 0 || phase == 4 {
        let state = state.add(i * s);
        let mut invalid = false;
        for k in 0..s {
            invalid |= !(*state.add(k)).is_finite();
        }
        let mut cost = 0f32;
        let mut held = true;
        for j in 0..d {
            let q = ((*state.add(j) - *center.add(j)) / *scale.add(j)) as f32;
            let v = (*state.add(j + d) / *scale.add(j) * 0.1) as f32;
            let g = *goal.add(i * d + j);
            *row.add(j) = q as f64;
            *row.add(j + d) = v as f64;
            *row.add(j + 2 * d) = g;
            *row.add(j + 3 * d) = 0.;
            *row.add(j + 4 * d) = 0.;
            let (c, h) = crate::score_joint(q, v, g as f32);
            cost += c;
            held &= h;
        }
        *row.add(5 * d) = 0.;
        *row.add(5 * d + 1) = if invalid {
            f64::NAN
        } else {
            (-cost / d as f32) as f64
        };
        *row.add(5 * d + 2) = held as u32 as f64;
        // On the final evaluation dispatch the hidden activations are dead.
        // Reduce all rewards (including any invalid-state marker) on device.
        if phase == 4 {
            let mut total = 0.;
            for k in 0..=t {
                let r = history.add((k * n + i) * (5 * d + 3));
                let reward = *r.add(5 * d + 1);
                if k > 0 || !reward.is_finite() {
                    total += reward;
                }
                if k > t - 5 {
                    *scratch.add(n * (k + 5 - t) + i) = *r.add(5 * d + 2);
                }
            }
            *scratch.add(i) = total;
            for k in 0..d {
                *scratch.add(6 * n + i * d + k) = *row.add(k);
            }
        }
    } else if hidden {
        let j = thread as usize;
        let w = if j < 64 { params } else { crit };
        if phase == 1 {
            *tmp.add(j) = tanh(dense(w, row, 3 * d, 64, j % 64));
        } else {
            let input = tmp.add(j / 64 * 64);
            *tmp.add(128 + j) = tanh(dense(w.add((3 * d + 1) * 64), input, 64, 64, j % 64));
        }
    } else {
        let offset = (3 * d + 1) * 64 + 65 * 64;
        let mut bad = !(*row.add(5 * d + 1)).is_finite();
        if std > 0. {
            let value = dense(crit.add(offset), tmp.add(192), 64, 1, 0);
            *row.add(5 * d) = value;
            bad |= !value.is_finite();
        }
        for j in 0..d {
            let idx = i * d + j;
            let mu = dense(params.add(offset), tmp.add(128), 64, d, j);
            let z = if std > 0. {
                mu + std * *bias.add(n * d + t * n * d + idx)
            } else {
                mu
            };
            *row.add(3 * d + j) = mu;
            *row.add(4 * d + j) = z;
            let cmd = crate::tracking_command(*goal.add(idx), tanh(z), residual != 0);
            let u = cmd * *gain.add(idx) + *bias.add(idx);
            let target = *center.add(j) + u.clamp(-1., 1.) * *scale.add(j);
            bad |= !u.is_finite() || !target.is_finite();
            *commands.add(2 * d * i + j) = if bad { 0. } else { target };
            *commands.add(2 * d * i + d + j) = 0.;
        }
        if bad {
            *row.add(5 * d + 1) = f64::NAN;
        }
        if s > 2 * d {
            *commands.add(n * 2 * d + i) = bad as u32 as f64;
        }
    }
}
