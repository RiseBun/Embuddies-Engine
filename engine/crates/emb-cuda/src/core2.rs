//! Core 2 one-thread-per-world rollouts. No legacy world conversion.
use crate::{Context, ResultD};
use emb_core2::step::packed::Packed;
use std::ptr::{addr_of, null_mut};

/// Initial state is [world,q followed by v]. Commands are time-major
/// [step,world,generalized forces followed by controls]. Output includes t0.
pub fn rollout(
    model: &Packed,
    initial: &[f64],
    commands: &[f64],
    worlds: usize,
    device: Option<i32>,
) -> ResultD<(Vec<f64>, String)> {
    let (n, u) = model.dims();
    if !(1..=4096).contains(&worlds)
        || !(1..=16).contains(&n)
        || u > 32
        || initial.len() != worlds * 2 * n
    {
        return Err("bad Core 2 batch shape".into());
    }
    let width = worlds * 2 * n;
    let steps = commands.len() / ((n + u) * worlds);
    if steps == 0
        || steps > 16384
        || commands.len() != steps * (n + u) * worlds
        || (steps + 1) * width > 16_777_216
        || commands.len() > 16_777_216
    {
        return Err("invalid or oversized Core 2 rollout".into());
    }
    if !initial.iter().chain(commands).all(|x| x.is_finite()) {
        return Err("nonfinite input".into());
    }
    let mut states = vec![0.; width * (steps + 1)];
    states[..width].copy_from_slice(initial);
    let Some(id) = device else {
        for t in 0..steps {
            let (old, new) = states.split_at_mut((t + 1) * width);
            new[..width].copy_from_slice(&old[t * width..]);
            for i in 0..worlds {
                let j = (t * worlds + i) * (n + u);
                if !model.step(
                    &mut new[i * 2 * n..(i + 1) * 2 * n],
                    &commands[j..j + n + u],
                ) {
                    return Err(format!("packed step failed at step {t} world {i}"));
                }
            }
        }
        return Ok((states, "CPU".into()));
    };
    let mut ctx = Context::new(id, c"core2_rollout")?;
    let _guard = ctx.enter()?;
    let api = ctx.api();
    // SAFETY: Packed is repr(C) with only fixed-size, 64-bit numeric fields.
    // Counts and offsets are bounded above, host/device both use 64-bit usize.
    // The context owns all three buffers. The synchronous read waits for kernels.
    unsafe {
        let bytes = std::mem::size_of_val(states.as_slice());
        for (i, (source, size, capacity)) in [
            (
                addr_of!(*model).cast(),
                std::mem::size_of_val(model),
                std::mem::size_of_val(model),
            ),
            (
                initial.as_ptr().cast(),
                std::mem::size_of_val(initial),
                bytes,
            ),
            (
                commands.as_ptr().cast(),
                std::mem::size_of_val(commands),
                std::mem::size_of_val(commands),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            api.check(
                (api.cuMemAlloc_v2)(&mut ctx.buffers[i], capacity),
                "allocate Core 2 buffer",
            )?;
            api.check(
                (api.cuMemcpyHtoD_v2)(ctx.buffers[i], source, size),
                "upload Core 2 buffer",
            )?;
        }
        let count = worlds as u32;
        // Limit work per launch on display GPUs, keeping all trajectories resident.
        for start in (0..steps as u32).step_by(8) {
            let end = (start + 8).min(steps as u32);
            let mut args = [
                addr_of!(ctx.buffers[0]).cast_mut().cast(),
                addr_of!(ctx.buffers[1]).cast_mut().cast(),
                addr_of!(ctx.buffers[2]).cast_mut().cast(),
                addr_of!(count).cast_mut().cast(),
                addr_of!(start).cast_mut().cast(),
                addr_of!(end).cast_mut().cast(),
            ];
            api.check(
                (api.cuLaunchKernel)(
                    ctx.function(),
                    count.div_ceil(32),
                    1,
                    1,
                    32,
                    1,
                    1,
                    0,
                    null_mut(),
                    args.as_mut_ptr(),
                    null_mut(),
                ),
                "launch core2_rollout",
            )?;
        }
        api.check(
            (api.cuMemcpyDtoH_v2)(states.as_mut_ptr().cast(), ctx.buffers[1], bytes),
            "read Core 2 trajectory",
        )?;
    }
    if let Some(i) = states.iter().position(|a| !a.is_finite()) {
        return Err(format!(
            "CUDA Core 2 failed at frame {} world {}",
            i / width,
            (i % width) / (2 * n)
        ));
    }
    Ok((states, ctx.name().to_owned()))
}
