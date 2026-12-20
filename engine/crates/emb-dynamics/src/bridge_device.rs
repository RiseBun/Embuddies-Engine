//! Device-only handoff between PPO sampling and optimization.
use crate::{asm, root64};
use core::f64::consts::{LN_2, TAU};

// Match the Rust trainer's SplitMix stream. A normal owns two consecutive
// draws, so its address depends only on sample index, never scheduling.
#[inline(always)]
fn uniform(seed: u64, j: usize) -> f64 {
    let mut x = seed.wrapping_add(0x9e3779b97f4a7c15u64.wrapping_mul(j as u64 + 1));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    (((x ^ (x >> 31)) >> 12) as f64 + 0.5) / 4503599627370496.
}
#[inline(always)]
fn normal(seed: u64, j: usize) -> f64 {
    // Uniform is strictly positive and normal. Reduce log to 2*atanh(r)
    // for |r| <= 1/3 and cosine to [-pi/2,pi/2] before Taylor expansion.
    let u = uniform(seed, j * 2);
    let bits = u.to_bits();
    let m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    let r = (m - 1.) / (m + 1.);
    let mut a = 0.;
    for k in (0..20).rev() {
        a = 1. / ((2 * k + 1) as f64) + r * r * a;
    }
    let log = ((bits >> 52) as f64 - 1023.) * LN_2 + 2. * r * a;
    let v = uniform(seed, 2 * j + 1);
    let u = if v > 0.5 { 1. - v } else { v };
    let x = TAU * if u > 0.25 { 0.5 - u } else { u };
    let mut c = 1.;
    for k in (1..=12).rev() {
        c = 1. - c * (x * x) / ((2 * k * (2 * k - 1)) as f64);
    }
    root64(-2. * log) * if u > 0.25 { -c } else { c }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ppo_bridge(
    bank: *mut f64,
    params: *mut f64,
    history: *const f64,
    work: *mut f64,
    temp: *mut f64,
    samples: u32,
    worlds: u32,
    dof: u32,
    std: f64,
    seed: u64,
    phase: u32,
) {
    let thread: u32;
    let block: u32;
    asm!("mov.u32 {}, %tid.x;",out(reg32)thread);
    asm!("mov.u32 {}, %ctaid.x;",out(reg32)block);
    let i = (block * 128 + thread) as usize;
    let (n, l, d) = (samples as usize, worlds as usize, dof as usize);
    let first = 64 * (3 * d + 1);
    let base = first + 65 * 64;
    let pi = base + 65 * d;
    let weights = pi + base + 65;
    let output = 4 + weights * 3;
    let obs = work.add(output);
    let z = obs.add(n * 3 * d);
    let old = z.add(n * d);
    let value = old.add(n);
    let reward = value.add(n);
    let order = reward.add(n);
    let indices = order.add(4 * n).cast::<u32>();
    match phase {
        0 => {
            if i < output {
                *work.add(i) = if i < 4 { 0. } else { *bank.add(i) };
            }
            if i < weights {
                let start = if i < pi { 0 } else { pi };
                let k = i - start;
                let (layer, width, height) = if k < first {
                    (0, 3 * d + 1, 64)
                } else if k < base {
                    (first, 65, 64)
                } else {
                    (base, 65, if start == 0 { d.max(1) } else { 1 })
                };
                let off = k - layer;
                *params.add(i) =
                    *bank.add(4 + start + layer + (off % height) * width + off / height);
            }
        }
        1 => {
            if i < n * d {
                *params.add(weights + 2 * d + 3 * d * l + i) = normal(seed, i);
            }
        }
        2 => {
            if i < n {
                let stride = 5 * d + 3;
                let row = history.add(i * stride);
                for k in 0..3 * d {
                    *obs.add(i * 3 * d + k) = *row.add(k);
                }
                let mut lp = 0.;
                for k in 0..d {
                    let sample = *row.add(4 * d + k);
                    *z.add(i * d + k) = sample;
                    let diff = (sample - *row.add(3 * d + k)) / std;
                    lp += diff * diff;
                }
                *old.add(i) = -0.5 * lp;
                *value.add(i) = *row.add(5 * d);
                *reward.add(i) = *row.add(l * stride + 5 * d + 1);
                for k in 0..4 {
                    let index = i + k * n;
                    *order.add(index) = *indices.add(index) as f64;
                }
            }
        }
        // Write only to the inactive bank. Host swaps banks after validating
        // all 256 stripes, the losses, the final physics frame and the summary.
        3 => {
            if i < 256 {
                let mut valid = true;
                let mut k = i;
                while k < output {
                    let x = *work.add(k);
                    *bank.add(k) = x;
                    valid &= x.is_finite() && (k < 4 + weights * 2 || x >= 0.);
                    k += 256;
                }
                let report = temp.add(l * (6 + d));
                if i < 4 {
                    *report.add(i) = *work.add(i) / (4 * n) as f64;
                }
                *report.add(4 + i) = if valid { 0. } else { f64::NAN };
            }
        }
        _ => {}
    }
}
