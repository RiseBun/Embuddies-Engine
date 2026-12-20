#![allow(non_upper_case_globals)]
// Copyright 2021 DeepMind Technologies Limited, Apache-2.0.
// Modified Rust translation of engine_support.c and engine_util_spatial.c.
// Checked slices replace raw pointer arithmetic. See THIRD_PARTY.md.
use crate::abi::{mjModel, mjtJoint::*, mjtState::*};
type Result<T> = std::result::Result<T, &'static str>;
const N: usize = mjNSTATE as usize;
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    sizes: [usize; N],
    total: usize,
}
impl Layout {
    pub fn from_model(m: &mjModel) -> Result<Self> {
        Self::new([
            m.nq,
            m.nv,
            m.na,
            m.nu,
            m.nbody,
            m.neq,
            m.nmocap,
            m.nuserdata,
            m.npluginstate,
        ])
    }
    pub fn new(d: [i32; 9]) -> Result<Self> {
        if d.iter().any(|&x| x < 0) {
            return Err("negative dimension");
        }
        let [q, v, a, u, b, e, m, user, plugin] = d.map(i64::from);
        let sizes = [1, q, v, a, v, u, v, 6 * b, e, 3 * m, 4 * m, user, plugin];
        let total = sizes.iter().sum::<i64>();
        if total > i32::MAX as i64 {
            return Err("state exceeds int range");
        }
        Ok(Self {
            sizes: sizes.map(|x| x as usize),
            total: total as usize,
        })
    }
    pub fn state_size(&self, spec: u32) -> Result<usize> {
        if spec >= 1 << N {
            return Err("invalid state mask");
        }
        Ok((0..N)
            .filter(|i| spec & (1 << i) != 0)
            .map(|i| self.sizes[i])
            .sum())
    }
    fn blocks(&self, spec: u32) -> impl Iterator<Item = (usize, usize, usize, usize)> + '_ {
        let (mut full, mut packed) = (0, 0);
        (0..N).filter_map(move |i| {
            let n = self.sizes[i];
            let row = (i, full, packed, n);
            full += n;
            if spec & (1 << i) == 0 {
                return None;
            }
            packed += n;
            Some(row)
        })
    }
    pub fn get_state(&self, full: &[f64], spec: u32, out: &mut [f64]) -> Result<()> {
        if full.len() != self.total || out.len() != self.state_size(spec)? {
            return Err("state length mismatch");
        }
        for (_, a, b, n) in self.blocks(spec) {
            out[b..b + n].copy_from_slice(&full[a..a + n]);
        }
        Ok(())
    }
    pub fn set_state(&self, full: &mut [f64], spec: u32, input: &[f64]) -> Result<()> {
        if full.len() != self.total || input.len() != self.state_size(spec)? {
            return Err("state length mismatch");
        }
        // Validate byte conversion before changing any part of the destination.
        for (i, _, b, n) in self.blocks(spec) {
            if 1 << i == mjSTATE_EQ_ACTIVE
                && input[b..b + n].iter().any(|&x| !(0.0..256.).contains(&x))
            {
                return Err("invalid equality byte");
            }
        }
        for (i, a, b, n) in self.blocks(spec) {
            if 1 << i == mjSTATE_EQ_ACTIVE {
                for k in 0..n {
                    full[a + k] = input[b + k] as u8 as f64;
                }
            } else {
                full[a..a + n].copy_from_slice(&input[b..b + n]);
            }
        }
        Ok(())
    }
    pub fn set_keyframe(&self, keys: &mut [f64], index: usize, full: &[f64]) -> Result<()> {
        let mask = (mjSTATE_TIME
            | mjSTATE_PHYSICS
            | mjSTATE_MOCAP_POS
            | mjSTATE_MOCAP_QUAT
            | mjSTATE_CTRL) as u32;
        let n = self.state_size(mask)?;
        if keys.len() % n != 0 || index >= keys.len() / n {
            return Err("invalid keyframe");
        }
        self.get_state(full, mask, &mut keys[index * n..index * n + n])
    }
}
pub(crate) fn normalize<const D: usize>(a: &mut [f64; D]) -> f64 {
    let length = a.iter().map(|v| v * v).sum::<f64>().sqrt();
    if length < 1e-15 {
        a.fill(0.);
        a[0] = 1.;
    } else if D != 4 || (length - 1.).abs() > 1e-15 {
        let inv = 1. / length;
        for x in a {
            *x *= inv;
        }
    }
    length
}
pub(crate) fn mul([w, x, y, z]: [f64; 4], [a, b, c, d]: [f64; 4]) -> [f64; 4] {
    [
        w * a - x * b - y * c - z * d,
        w * b + x * a + y * d - z * c,
        w * c - x * d + y * a + z * b,
        w * d + x * c - y * b + z * a,
    ]
}
fn rotation(q: &[f64], mut v: [f64; 3], h: f64) -> [f64; 4] {
    let angle = h * normalize(&mut v);
    let (s, c) = (angle * 0.5).sin_cos();
    let mut a = [q[0], q[1], q[2], q[3]];
    normalize(&mut a);
    mul(a, [c, s * v[0], s * v[1], s * v[2]])
}
fn difference(q: &[f64], p: &[f64], dt: f64) -> [f64; 3] {
    let [w, x, y, z] = mul([q[0], -q[1], -q[2], -q[3]], [p[0], p[1], p[2], p[3]]);
    let mut axis = [x, y, z];
    let mut speed = 2. * normalize(&mut axis).atan2(w);
    if speed > std::f64::consts::PI {
        speed -= std::f64::consts::TAU;
    }
    axis.map(|x| x * speed * (1. / dt))
}
#[derive(Debug)]
pub struct Joints {
    pub(crate) entries: Vec<(usize, usize, usize, bool)>,
    pub(crate) nq: usize,
    pub(crate) nv: usize,
}
impl Joints {
    pub fn new(types: &[i32]) -> Result<Self> {
        let (mut nq, mut nv) = (0, 0);
        let mut entries = Vec::with_capacity(types.len());
        for &k in types {
            let (linear, spin) = match k {
                mjJNT_FREE => (3, true),
                mjJNT_BALL => (0, true),
                mjJNT_HINGE | mjJNT_SLIDE => (1, false),
                _ => return Err("invalid joint type"),
            };
            entries.push((nq, nv, linear, spin));
            nq += linear + 4 * spin as usize;
            nv += linear + 3 * spin as usize;
        }
        Ok(Self { entries, nq, nv })
    }
    pub fn normalize_quat(&self, q: &mut [f64]) -> Result<()> {
        if q.len() != self.nq {
            return Err("qpos length");
        }
        for &(a, _, n, spin) in &self.entries {
            if spin {
                normalize::<4>((&mut q[a + n..a + n + 4]).try_into().unwrap());
            }
        }
        Ok(())
    }
    pub fn integrate_pos(&self, q: &mut [f64], v: &[f64], dt: f64) -> Result<()> {
        if q.len() != self.nq || v.len() != self.nv || !dt.is_finite() {
            return Err("invalid integration input");
        }
        for &(a, b, n, spin) in &self.entries {
            for k in 0..n {
                q[a + k] += dt * v[b + k];
            }
            if spin {
                let x = rotation(&q[a + n..], v[b + n..b + n + 3].try_into().unwrap(), dt);
                q[a + n..a + n + 4].copy_from_slice(&x);
            }
        }
        Ok(())
    }
    pub fn differentiate_pos(&self, q: &[f64], p: &[f64], dt: f64) -> Result<Vec<f64>> {
        if q.len() != self.nq || p.len() != self.nq || dt == 0. || !dt.is_finite() {
            return Err("invalid differentiation input");
        }
        let mut v = vec![0.; self.nv];
        for &(a, b, n, spin) in &self.entries {
            for k in 0..n {
                v[b + k] = (p[a + k] - q[a + k]) / dt;
            }
            if spin {
                v[b + n..b + n + 3].copy_from_slice(&difference(&q[a + n..], &p[a + n..], dt));
            }
        }
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_inputs_leave_state_unchanged() {
        let layout = Layout::new([2, 2, 0, 0, 1, 1, 0, 0, 0]).unwrap();
        let mut full = vec![4.; layout.total];
        let old = full.clone();
        assert!(layout
            .set_state(
                &mut full,
                (mjSTATE_TIME | mjSTATE_EQ_ACTIVE) as u32,
                &[2., 256.]
            )
            .is_err());
        assert!(layout.set_state(&mut full, 1, &[]).is_err());
        assert_eq!(old, full);
        assert!(layout.state_size(1 << 13).is_err());
        assert!(Layout::new([i32::MAX; 9]).is_err());
    }
    #[test]
    fn keyframes_skip_solver_inputs() {
        let l = Layout::new([1, 1, 1, 1, 1, 1, 1, 2, 1]).unwrap();
        let x = (0..l.total).map(|i| i as f64).collect::<Vec<_>>();
        let mut keys = [0.; 24];
        l.set_keyframe(&mut keys, 1, &x).unwrap();
        assert_eq!(
            &keys[12..],
            &[0., 1., 2., 3., 5., 14., 15., 16., 17., 18., 19., 20.]
        );
        assert!(l.set_keyframe(&mut keys, 2, &x).is_err());
    }
    #[test]
    fn joint_domains() {
        let j = Joints::new(&[mjJNT_BALL]).unwrap();
        let mut q = [0.; 4];
        j.normalize_quat(&mut q).unwrap();
        assert_eq!(q, [1., 0., 0., 0.]);
        assert!(j.integrate_pos(&mut q, &[0.; 4], 1.).is_err());
        assert!(j.differentiate_pos(&q, &q, 0.).is_err());
        assert!(Joints::new(&[4]).is_err());
    }
}
