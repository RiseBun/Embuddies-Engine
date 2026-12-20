// Fixed ABI between rustc host and PTX builds. All fields are 64-bit words.
// Do not transfer Rust Option, bool, Vec or compiler-dependent struct layouts.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct DeviceLink {
    parent: i64,
    slide: i64,
    coupled: i64,
    offset: V,
    axis: V,
    com: V,
    mass: f64,
    rest: [f64; 4],
    gravcomp: f64,
    inertia: R,
    armature: f64,
    damping: f64,
    kp: f64,
    home: f64,
    kd: f64,
    effort: f64,
    limits: [f64; 2],
    response: [f64; 2],
    input: [f64; 3],
}
const _: () = assert!(core::mem::size_of::<DeviceLink>() == 40 * 8);
pub const GPU_LIMIT: usize = 12;
#[cfg(target_arch = "nvptx64")]
impl DeviceLink {
    fn decode(self) -> Link {
        Link {
            input: (self.input[1] < self.input[2]).then_some(self.input),
            parent: (self.parent >= 0).then_some(self.parent as usize),
            slide: self.slide & 1 != 0,
            coupled: (self.coupled >= 0).then_some(self.coupled as usize),
            offset: self.offset,
            axis: self.axis,
            com: self.com,
            mass: self.mass,
            rest: self.rest,
            gravcomp: self.gravcomp,
            inertia: self.inertia,
            armature: self.armature,
            damping: self.damping,
            kp: self.kp,
            home: self.home,
            kd: self.kd,
            effort: self.effort,
            limits: self.limits,
            limit_response: (self.response[0] > 0.).then_some(self.response),
        }
    }
}
#[cfg(not(target_arch = "nvptx64"))]
impl Model {
    pub fn device_links(&self) -> Result<Vec<DeviceLink>, &'static str> {
        if self.fluid.enabled() {
            return Err("use CUDA contact batch for fluid forces");
        }
        if !self.tendons.is_empty() {
            return Err("use CUDA contact batch for tendon models");
        }
        if self.gravity != [0., 0., -9.81] {
            return Err("joint-only CUDA requires standard gravity");
        }
        self.contact_device_links()
    }
    /// Contact batches carry per-world gravity in their settings record.
    pub fn contact_device_links(&self) -> Result<Vec<DeviceLink>, &'static str> {
        if self.links.is_empty()
            || self.links.len() > GPU_LIMIT
            || self
                .links
                .iter()
                .any(|l| !l.slide && l.limits.iter().any(|x| x.abs() > 64.))
        {
            return Err("CUDA expects 1..12 joints, and hinge limits within +/-64 rad");
        }
        Ok(self
            .links
            .iter()
            .map(|l| DeviceLink {
                input: l.input.unwrap_or([0.; 3]),
                parent: l.parent.map_or(-1, |i| i as i64),
                // Low bit identifies a slide. Upper bits carry the lane integrator.
                slide: l.slide as i64 | ((self.integrator as i64) << 1),
                coupled: l.coupled.map_or(-1, |i| i as i64),
                offset: l.offset,
                axis: l.axis,
                com: l.com,
                mass: l.mass,
                rest: l.rest,
                gravcomp: l.gravcomp,
                inertia: l.inertia,
                armature: l.armature,
                damping: l.damping,
                kp: l.kp,
                home: l.home,
                kd: l.kd,
                effort: l.effort,
                limits: l.limits,
                response: l.limit_response.unwrap_or([0.; 2]),
            })
            .collect())
    }
    pub fn timestep(&self) -> f64 {
        self.dt
    }
}
