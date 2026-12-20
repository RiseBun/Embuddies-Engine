//! Packed, transactional PPO update. No mutable launch state is shared between
//! trainers. Each phase consumes only completed outputs of earlier launches.
use crate::{actor_device::tanh, asm, root64};

#[inline(always)]
fn exp(x: f64) -> f64 {
    if x < -745. {
        return 0.;
    }
    if !x.is_finite() || x > 709.78 {
        return f64::NAN;
    }
    let k = (x * core::f64::consts::LOG2_E + 0.5f64.copysign(x)) as i32;
    let r = (x - k as f64 * 0.6931471803691238) - k as f64 * 1.9082149292705877e-10;
    let mut v = 1.;
    for j in (1..=15).rev() {
        v = 1. + v * r / (j as f64);
    }
    let a = k / 2;
    (v * f64::from_bits(((a + 1023) as u64) << 52)) * f64::from_bits(((k - a + 1023) as u64) << 52)
}
#[inline(always)]
unsafe fn dot(w: *const f64, x: *const f64, n: usize) -> f64 {
    let mut v = *w.add(n);
    for j in 0..n {
        v += *w.add(j) * *x.add(j);
    }
    v
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ppo_step(
    p: *mut f64,
    samples: u32,
    lanes: u32,
    dof: u32,
    offset: u32,
    size: u32,
    phase: u32,
    lr: f64,
    std: f64,
    bc1: f64,
    bc2: f64,
) {
    let thread: u32;
    let block: u32;
    asm!("mov.u32 {}, %tid.x;",out(reg32)thread);
    asm!("mov.u32 {}, %ctaid.x;",out(reg32)block);
    let i = (block * 128 + thread) as usize;
    let (n, l, d, m) = (
        samples as usize,
        lanes as usize,
        dof as usize,
        size as usize,
    );
    let x = 3 * d;
    let base = 64 * (x + 1) + 65 * 64;
    let pi = base + 65 * d;
    let count = pi + base + 65;
    // Host input: stats, parameters, moments, trajectory and 4 permutations.
    let w = p.add(4);
    let obs = w.add(count * 3);
    let z = obs.add(n * x);
    let old = z.add(n * d);
    let val = old.add(n);
    let rew = val.add(n);
    let perm = rew.add(n);
    let adv = perm.add(4 * n);
    let ret = adv.add(n);
    let mean = ret.add(n);
    let part = mean.add(2);
    if phase == 0 {
        if i < l {
            let mut a = 0.;
            let mut tail = 0.;
            for j in (0..n / l).rev() {
                let k = j * l + i;
                let v = *val.add(k);
                a = *rew.add(k) - v + (0.97 * tail + 0.97 * 0.95 * a);
                *adv.add(k) = a;
                *ret.add(k) = a + v;
                tail = v;
            }
        }
        return;
    }
    if phase == 1 || phase == 3 {
        let mut s = 0.;
        let mut j = i;
        while j < n {
            let a = *adv.add(j);
            let u = if phase == 1 {
                a
            } else {
                let r = a - *mean;
                r * r
            };
            s += u;
            j += 256;
        }
        *part.add(i) = s;
        return;
    }
    if phase == 2 || phase == 4 {
        if i == 0 {
            let mut s = 0.;
            for j in 0..256 {
                s += *part.add(j);
            }
            if phase == 2 {
                *mean = s / n as f64;
            } else {
                *mean.add(1) = root64(s / (n - 1) as f64) + 1e-8;
            }
        }
        return;
    }
    // Mini-batch rows: input, actor/critic activations, output gradients,
    // hidden gradients, and four diagnostics per sample.
    let a = part.add(256);
    let b = a.add(m * x);
    let c = b.add(128 * m);
    let dy = c.add(128 * m);
    let dc = dy.add((d + 1) * m);
    let db = dc.add(128 * m);
    let loss = db.add(128 * m);
    let grad = loss.add(4 * m);
    let slice = grad.add(count);
    let row = i / 128;
    let j = i % 64;
    let net = (i % 128) / 64;
    let start = net * pi;
    let width = if net == 0 { d } else { 1 };
    let idx = |r: usize| *perm.add(offset as usize + r) as usize;
    match phase {
        5 => {
            let src = obs.add(idx(row) * x);
            if i % 128 < x {
                *a.add(row * x + j) = *src.add(j);
            }
            *b.add(i) = tanh(dot(w.add(start + j * (x + 1)), src, x));
        }
        6 => {
            *c.add(i) = tanh(dot(
                w.add(start + 64 * (x + 1) + 65 * j),
                b.add(row * 128 + 64 * net),
                64,
            ))
        }
        7 => {
            if i < m {
                let k = idx(i);
                let mut lp = 0.;
                let y = dy.add(i * (d + 1));
                for u in 0..d {
                    let diff = dot(w.add(base + 65 * u), c.add(i * 128), 64) - *z.add(k * d + u);
                    *y.add(u) = diff;
                    let r = diff / std;
                    lp += r * r;
                }
                let delta = -0.5 * lp - *old.add(k);
                let ratio = exp(delta);
                let clipped = ratio.clamp(0.8, 1.2);
                let advantage = (*adv.add(k) - *mean) / *mean.add(1);
                let obj = ratio * advantage;
                let bound = clipped * advantage;
                let err = dot(w.add(pi + base), c.add(i * 128 + 64), 64) - *ret.add(k);
                *loss.add(4 * i) = -obj.min(bound);
                *loss.add(4 * i + 1) = 0.5 * err * err;
                *loss.add(4 * i + 2) = ratio - 1. - delta;
                *loss.add(4 * i + 3) = if ratio != clipped { 1. } else { 0. };
                for u in 0..d {
                    *y.add(u) = if obj <= bound {
                        obj * *y.add(u) / (std * std)
                    } else {
                        0.
                    };
                }
                *y.add(d) = err;
            }
        }
        8 | 9 => {
            let (len, src, at, h, out) = if phase == 8 {
                (width, dy.add(row * (d + 1) + net * d), base, c, dc)
            } else {
                (64, dc.add(row * 128 + 64 * net), 64 * (x + 1), b, db)
            };
            let mut v = 0.;
            for u in 0..len {
                v += *src.add(u) * *w.add(start + at + u * 65 + j);
            }
            let v0 = *h.add(i);
            *out.add(i) = v * (1. - v0 * v0);
        }
        10 => {
            let k = i / 16;
            if k >= count {
                return;
            }
            let nn = if k >= pi { 1 } else { 0 };
            let u = k - nn * pi;
            let (input, step, delta, pitch, id, dim) = if u < 64 * (x + 1) {
                (a, x, db.add(64 * nn), 128, u, x)
            } else if u < base {
                (
                    b.add(64 * nn),
                    128,
                    dc.add(64 * nn),
                    128,
                    u - 64 * (x + 1),
                    64,
                )
            } else {
                (c.add(64 * nn), 128, dy.add(d * nn), d + 1, u - base, 64)
            };
            let col = id % (dim + 1);
            let output = id / (dim + 1);
            let mut sum = 0.;
            let mut r = i % 16;
            while r < m {
                let v = if col == dim {
                    1.
                } else {
                    *input.add(r * step + col)
                };
                sum += v * *delta.add(r * pitch + output);
                r += 16;
            }
            *slice.add(i) = sum;
        }
        11 => {
            let mut k = i;
            let mut norm = 0.;
            while k < count {
                let mut s = 0.;
                for u in 0..16 {
                    s += *slice.add(k * 16 + u);
                }
                *grad.add(k) = s;
                norm += s * s;
                k += 256;
            }
            *part.add(i) = norm;
            if i < 4 {
                let mut v = *p.add(i);
                for r in 0..m {
                    v += *loss.add(4 * r + i);
                }
                *p.add(i) = v;
            }
        }
        12 => {
            if i == 0 {
                let mut total = 0.;
                for u in 0..256 {
                    total += *part.add(u);
                }
                let norm = root64(total) / m as f64;
                *part = if norm.is_finite() {
                    (0.5 / (norm + 1e-6)).min(1.) / m as f64
                } else {
                    f64::NAN
                };
            }
        }
        13 => {
            if i < count {
                let u = *grad.add(i) * *part;
                let mm = w.add(count + i);
                let vv = w.add(2 * count + i);
                *mm = 0.9 * *mm + 0.1 * u;
                *vv = 0.999 * *vv + 0.001 * u * u;
                *w.add(i) -= lr * (*mm / bc1) / (root64(*vv / bc2) + 1e-8);
            }
        }
        _ => {}
    }
}
