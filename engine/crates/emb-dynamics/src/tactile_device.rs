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
