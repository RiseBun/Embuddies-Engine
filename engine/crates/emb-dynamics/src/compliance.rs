// Copyright 2021 DeepMind Technologies Limited
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Modified for Embuddies, shared CPU/CUDA equations. See THIRD_PARTY.md.
// Adapted from getimpedance, mj_diagApprox and mj_makeConstraint
// in MuJoCo 3.3.1. The host precomputes the inverse weights at home.
#[derive(Clone, Copy, Debug)]
pub struct Compliance {
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    weight: f64,
}
impl Compliance {
    pub fn new(solref: [f64; 2], solimp: [f64; 5]) -> Result<Self, &'static str> {
        let [t, r] = solref;
        let [lo, hi, width, mid, power] = solimp;
        if !solref.iter().chain(&solimp).all(|x| x.is_finite())
            || !((t > 0. && r > 0.) || (t <= 0. && r <= 0.))
            || width < 0.
            || !(1.0..=64.).contains(&power)
        {
            return Err("invalid equality solref or solimp");
        }
        let clamp = |x: f64| x.clamp(0.0001, 0.9999);
        Ok(Self {
            solref,
            solimp: [clamp(lo), clamp(hi), width, clamp(mid), power],
            weight: 0.,
        })
    }
    // Fractional powers on [0,1]. Binary decomposition avoids device libm.
    fn power(mut x: f64, p: f64) -> f64 {
        let mut whole = p as u32;
        let mut fraction = p - whole as f64;
        let mut y = 1.;
        let mut base = x;
        while whole > 0 {
            if whole & 1 == 1 {
                y *= base
            }
            base *= base;
            whole >>= 1;
        }
        for _ in 0..53 {
            if fraction == 0. {
                break;
            }
            x = root64(x);
            fraction *= 2.;
            if fraction >= 1. {
                y *= x;
                fraction -= 1.;
            }
        }
        y
    }
    fn coefficients(self, gap: f64, h: f64) -> (f64, f64, f64) {
        let [lo, hi, width, mid, p] = self.solimp;
        let x = (gap / width.max(1e-15)).min(1.);
        let y = if width <= 1e-15 {
            0.5
        } else if x <= mid {
            mid * Self::power(x / mid, p)
        } else {
            1. - (1. - mid) * Self::power((1. - x) / (1. - mid), p)
        };
        let d = lo + (hi - lo) * y;
        let [t, r] = self.solref;
        let (k, b) = if t > 0. {
            let time = t.max(2. * h);
            let tau = hi * time * r;
            (1. / (tau * tau).max(1e-15), 2. / (hi * time).max(1e-15))
        } else {
            (-t / (hi * hi), -r / hi)
        };
        (d * k, b, ((1. - d) * self.weight / d).max(1e-15))
    }
}

#[cfg(not(target_arch = "nvptx64"))]
fn home_weight(
    world: &World,
    f: &[Frame],
    mass: &crate::inertia::MassOperator<'_>,
    id: usize,
    law: Law,
) -> Result<f64, &'static str> {
    let n = f.len();
    if id >= n {
        let b = &world.bodies[id - n];
        return Ok(if matches!(law, Law::Rotation(..)) {
            ID.iter().map(|&a| dot(a, b.inv(a))).sum::<f64>() / 3.
        } else {
            1. / b.mass
        });
    }
    if matches!(law, Law::Joint(_)) {
        let mut j = vec![0.; n];
        j[id] = 1.;
        return Ok(mass.solve(&j)?[id]);
    }
    let center = add(f[id].p, rotate(f[id].r, world.model.links[id].com));
    let mut sum = 0.;
    for axis in ID {
        let mut j = vec![0.; n];
        let mut k = Some(id);
        while let Some(i) = k {
            let link = &world.model.links[i];
            let dir = if matches!(law, Law::Rotation(..)) {
                if link.slide {
                    [0.; 3]
                } else {
                    f[i].axis
                }
            } else if link.slide {
                f[i].axis
            } else {
                cross(f[i].axis, sub(center, f[i].p))
            };
            j[i] = dot(axis, dir);
            k = link.parent;
        }
        sum += j
            .iter()
            .zip(mass.solve(&j)?)
            .map(|(a, b)| a * b)
            .sum::<f64>();
    }
    Ok(sum / 3.)
}
