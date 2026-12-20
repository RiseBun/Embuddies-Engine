// Descriptor layout is shared by host and NVPTX. Part indices are
// authored IDs in contact records, not per-cell collider indices.
#[repr(C)]
pub struct SensorFrame {
    mask: [u64; MAX_COLLIDERS / 64],
    origin: V,
    axes: R,
}
#[cfg(target_arch = "nvptx64")]
impl SensorFrame {
    fn includes(&self, part: usize) -> bool {
        part < MAX_COLLIDERS && self.mask[part / 64] & (1u64 << (part % 64)) != 0
    }
    fn sample(&self, state: &[f64], n: usize, dt: f64, validate: bool) -> Wrench {
        let hits = state[2 * n + 3] as usize;
        let count = state[2 * n + 2] as usize;
        if !state[0].is_finite()
            || count > MAX_COLLIDERS
            || hits > MAX_HITS
            || width(n, count) != state.len()
            || (validate && !state.iter().all(|v| v.is_finite()))
        {
            return [f64::NAN; 6];
        }
        let mut force = [0.; 3];
        let mut torque = [0.; 3];
        let start = 2 * n + 4 + count * BODY_WORDS;
        for j in 0..hits {
            let hit = &state[start + j * HIT_WORDS..];
            let a = self.includes(hit[0] as usize);
            let b = self.includes(hit[1] as usize);
            if a == b {
                continue;
            }
            let impulse = mul(triple(hit, 9), if b { 1. } else { -1. });
            force = add(force, impulse);
            torque = add(torque, cross(sub(triple(hit, 2), self.origin), impulse));
        }
        core::array::from_fn(|i| dot(self.axes[i % 3], if i < 3 { force } else { torque }) / dt)
    }
}
#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gather_tactile(
    current: *const f64,
    frames: *const SensorFrame,
    output: *mut Wrench,
    worlds: u32,
    sensors: u32,
    n: u32,
    stride: u32,
    dt: f64,
) {
    let tid: u32;
    let block: u32;
    let size: u32;
    asm!("mov.u32 {}, %tid.x;",out(reg32) tid);
    asm!("mov.u32 {}, %ctaid.x;",out(reg32) block);
    asm!("mov.u32 {}, %ntid.x;",out(reg32) size);
    let i = block * size + tid;
    if sensors == 0 || i >= worlds * sensors {
        return;
    }
    let sensor = i % sensors;
    let start = (i / sensors) as usize * stride as usize;
    let state = core::slice::from_raw_parts(current.add(start), stride as usize);
    *output.add(i as usize) =
        (*frames.add(sensor as usize)).sample(state, n as usize, dt, sensor == 0);
}

/// Consecutive samples above a shear/normal threshold on either loaded pad.
/// Shared by the host and the NVPTX controller. Rescale to avoid squaring
/// dimensional inputs that may be very large or very small.
pub fn reflex_streak(pads: [Wrench; 2], floor: f64, threshold: f64, previous: u32) -> Option<u32> {
    if !(floor.is_finite() && floor > 0. && threshold.is_finite() && threshold > 0.)
        || !pads.iter().flatten().all(|x| x.is_finite())
    {
        return None;
    }
    if pads.iter().any(|p| p[0] < floor) {
        return Some(0);
    }
    for p in pads {
        let scale = p[1].abs().max(p[2].abs());
        if scale == 0. {
            continue;
        }
        let y = p[1] / scale;
        let z = p[2] / scale;
        if (scale / p[0]) * root64(y * y + z * z) >= threshold {
            return Some(previous.saturating_add(1));
        }
    }
    Some(0)
}

// One thread owns one world. Commands are laid out as targets/efforts,
// skip flags, optional loads, alternate targets, trigger indices, streaks.
// No host callback or readback is required between decisions.
#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn tactile_reflex(
    state: *const f64,
    frames: *const SensorFrame,
    commands: *mut f64,
    worlds: u32,
    n: u32,
    stride: u32,
    dt: f64,
    extra: u32,
    index: u32,
    floor: f64,
    threshold: f64,
    confirm: u32,
    learned: u32,
) {
    let tid: u32;
    let block: u32;
    let size: u32;
    asm!("mov.u32 {}, %tid.x;",out(reg32) tid);
    asm!("mov.u32 {}, %ctaid.x;",out(reg32) block);
    asm!("mov.u32 {}, %ntid.x;",out(reg32) size);
    let i = (block * size + tid) as usize;
    if i >= worlds as usize {
        return;
    }
    let n = n as usize;
    let count = worlds as usize;
    let alternate = commands.add(extra as usize);
    let trigger = alternate.add(count * n + i);
    let streak = trigger.add(count);
    if *trigger == -2. {
        return;
    }
    let x = core::slice::from_raw_parts(state.add(i * stride as usize), stride as usize);
    let pair = [
        (*frames).sample(x, n, dt, true),
        (*frames.add(1)).sample(x, n, dt, false),
    ];
    let decision = if learned == 1 {
        // The host appends one shared, validated network after both counters.
        let weights = &*alternate.add(count * (n + 2)).cast::<policy::Weights>();
        policy::streak(weights, pair, *streak as u32)
    } else {
        reflex_streak(pair, floor, threshold, *streak as u32)
    };
    let Some(next) = decision else {
        *trigger = -2.;
        *commands.add(2 * n * count + i) = 1.;
        return;
    };
    *streak = next as f64;
    if *trigger == -1. && next >= confirm {
        *trigger = index as f64;
        for j in 0..n {
            *commands.add(2 * i * n + j) = *alternate.add(i * n + j)
        }
    }
}
