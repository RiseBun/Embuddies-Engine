//! Deterministic pinhole sensor. The optical axis measures depth, not ray length.
use crate::{collision::Shape, contact::World, *};
pub struct Camera {
    pub width: usize,
    pub height: usize,
    pub intrinsics: [f64; 4],
    pub origin: V,
    /// Camera-to-world columns in right, down, forward order.
    pub axes: R,
}
#[derive(Default)]
pub struct Image {
    pub rgb: Vec<u8>,
    pub depth: Vec<u8>,
    pub ids: Vec<u8>,
    pub normals: Vec<u8>,
}
fn intersect(s: &Shape, o: V, d: V) -> Option<(f64, V)> {
    let p = sub(o, s.p);
    if s.sphere {
        let a = dot(d, d);
        let b = dot(d, p);
        let c = dot(p, p) - s.half[0] * s.half[0];
        let disc = b * b - a * c;
        if disc < 0. {
            return None;
        }
        let mut t = (-b - disc.sqrt()) / a;
        if t <= 1e-7 {
            t = (-b + disc.sqrt()) / a;
        }
        return (t > 1e-7).then(|| (t, mul(add(p, mul(d, t)), 1. / s.half[0])));
    }
    let mut near = f64::NEG_INFINITY;
    let mut far = f64::INFINITY;
    let mut front = [0.; 3];
    let mut back = front;
    for i in 0..3 {
        let v = dot(s.r[i], d);
        let x = dot(s.r[i], p);
        let h = s.half[i];
        if v.abs() < 1e-14 {
            if x.abs() > h {
                return None;
            }
            continue;
        }
        let sign = v.signum();
        let a = (-sign * h - x) / v;
        let b = (sign * h - x) / v;
        if a > near {
            near = a;
            front = mul(s.r[i], -sign)
        }
        if b < far {
            far = b;
            back = mul(s.r[i], sign)
        }
        if far < near || far <= 1e-7 {
            return None;
        }
    }
    Some(if near > 1e-7 {
        (near, front)
    } else {
        (far, back)
    })
}
impl Camera {
    pub fn render(&self, world: &World, colors: &[V]) -> Result<Image, &'static str> {
        let [fx, fy, cx, cy] = self.intrinsics;
        if self.width == 0
            || self.height == 0
            || self.width.saturating_mul(self.height) > 4194304
            || fx <= 0.
            || fy <= 0.
            || !self
                .origin
                .iter()
                .chain(&self.intrinsics)
                .chain(self.axes.iter().flatten())
                .all(|x| x.is_finite())
            || self.axes.iter().any(|a| (dot(*a, *a) - 1.).abs() > 1e-7)
            || (dot(cross(self.axes[0], self.axes[1]), self.axes[2]) - 1.).abs() > 1e-10
            || colors.len() != world.bodies().len()
            || colors.iter().flatten().any(|x| !(0.0..=1.).contains(x))
        {
            return Err("invalid camera or colors");
        }
        let shapes = world.shapes();
        let mut image = Image::default();
        let sun = [-0.48, -0.36, 0.8];
        for y in 0..self.height {
            for x in 0..self.width {
                let d = rotate(self.axes, [(x as f64 - cx) / fx, (y as f64 - cy) / fy, 1.]);
                let mut z = f64::INFINITY;
                let mut normal = [0.; 3];
                let mut id = 0u16;
                for (i, s) in shapes.iter().enumerate() {
                    if let Some((t, n)) = intersect(s, self.origin, d) {
                        if t < z {
                            z = t;
                            normal = n;
                            id = (i + 1) as u16
                        }
                    }
                }
                if id == 0 {
                    image.rgb.extend([22, 26, 32]);
                    z = 0.;
                } else {
                    let point = add(add(self.origin, mul(d, z)), mul(normal, 1e-6));
                    let mut light = dot(normal, sun).max(0.);
                    if light > 0. && shapes.iter().any(|s| intersect(s, point, sun).is_some()) {
                        light = 0.
                    }
                    let gain = 0.22 + 0.08 * normal[2] + 0.7 * light;
                    image.rgb.extend(
                        colors[id as usize - 1]
                            .map(|v| (255. * (v * gain).powf(1. / 2.2)).round() as u8),
                    );
                }
                image.depth.extend((z as f32).to_le_bytes());
                image.ids.extend(id.to_le_bytes());
                for n in normal {
                    image.normals.extend((n as f32).to_le_bytes())
                }
            }
        }
        Ok(image)
    }
}
