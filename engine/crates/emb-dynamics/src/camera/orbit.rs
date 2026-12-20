//! Camera model shared by rendering, subpixel selection and constrained edits.
use super::*;
pub struct Orbit {
    pub camera: Camera,
}
impl Orbit {
    pub fn new([az, el, dist, ratio]: [f64; 4]) -> Result<Self, &'static str> {
        if !(0.25..=6.).contains(&dist) {
            return Err("invalid orbit");
        }
        Self::focused([az, el, dist, ratio], [0., 0., 0.25])
    }
    pub fn focused([az, el, dist, ratio]: [f64; 4], target: V) -> Result<Self, &'static str> {
        if !target.iter().all(|x| x.is_finite() && x.abs() <= 1e6)
            || !(-360.0..=360.).contains(&az)
            || !(-89.0..=0.).contains(&el)
            || !(0.01..=100.).contains(&dist)
            || !(0.6..=2.6).contains(&ratio)
        {
            return Err("invalid orbit");
        }
        let (s, c) = az.to_radians().sin_cos();
        let (t, u) = el.to_radians().sin_cos();
        let right = [s, -c, 0.];
        let forward = [c * u, s * u, t];
        let down = cross(forward, right);
        let origin = sub(target, mul(forward, dist * (1.14 / ratio).max(0.82)));
        let h = (960. / ratio).min(720.).round();
        let w = (h * ratio).round();
        let f = h / (2. * (std::f64::consts::PI / 8.).tan());
        Ok(Self {
            camera: Camera {
                width: w as usize,
                height: h as usize,
                intrinsics: [f, f, (w - 1.) / 2., (h - 1.) / 2.],
                origin,
                axes: [right, down, forward],
            },
        })
    }
    /// Coordinates are fractions of the displayed image, excluding letterbox bars.
    pub fn pixel(&self, uv: [f64; 2]) -> Result<[f64; 4], &'static str> {
        if !uv.iter().all(|x| (0.0..=1.).contains(x)) {
            return Err("outside image");
        }
        let c = &self.camera;
        let [fx, fy, cx, cy] = c.intrinsics;
        let index = |x: f64, n: usize| (x * n as f64).floor().min((n - 1) as f64);
        Ok([
            fx,
            fy,
            cx - index(uv[0], c.width),
            cy - index(uv[1], c.height),
        ])
    }
    pub fn translate(
        &self,
        start: [f64; 2],
        end: [f64; 2],
        z: f64,
        mode: &str,
        snap: f64,
    ) -> Result<[V; 2], &'static str> {
        if !z.is_finite() || z <= 0. || !(0.0..=1.).contains(&snap) {
            return Err("invalid depth or snap");
        }
        let ray = |uv| -> Result<V, &'static str> {
            let [fx, fy, x, y] = self.pixel(uv)?;
            Ok(rotate(self.camera.axes, [-x / fx, -y / fy, 1.]))
        };
        let a = ray(start)?;
        let b = ray(end)?;
        let at = mul(a, z);
        let mut delta = match mode {
            "screen" => sub(mul(b, z), at),
            "xy" => {
                if b[2].abs() < 1e-4 || at[2] / b[2] <= 0. {
                    return Err("horizontal plane behind camera or edge-on");
                }
                let mut v = sub(mul(b, at[2] / b[2]), at);
                v[2] = 0.;
                v
            }
            "x" | "y" | "z" => {
                let k = match mode {
                    "x" => 0,
                    "y" => 1,
                    _ => 2,
                };
                // Closest points of the end ray and the axis through the hit.
                let denom = dot(b, b) - b[k] * b[k];
                if denom < 1e-5 {
                    return Err("axis parallel to camera ray");
                }
                let t = (dot(b, at) - b[k] * at[k]) / denom;
                if t <= 0. {
                    return Err("axis behind camera");
                }
                let mut v = [0.; 3];
                v[k] = b[k] * t - at[k];
                v
            }
            _ => return Err("unknown constraint"),
        };
        if snap > 0. {
            delta = delta.map(|v| (v / snap).round() * snap);
        }
        if delta.iter().any(|v| !v.is_finite() || v.abs() > 20.) {
            return Err("move out of bounds");
        }
        Ok([add(self.camera.origin, at), delta])
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn center_and_constraints() {
        let c = Orbit::new([90., -30., 2., 1.6]).unwrap();
        let a = [0.5, 0.5];
        let b = [0.6, 0.4];
        let [p, d] = c.translate(a, b, 1.64, "xy", 0.01).unwrap();
        assert!(p[0].abs() < 0.002 && (p[2] - 0.25).abs() < 0.002);
        assert!(d[0] > 0.1 && d[1] > 0. && d[2] == 0.);
        let x = c.translate(a, b, 1.64, "x", 0.01).unwrap()[1];
        assert!(x[0] > 0.1 && x[1] == 0. && x[2] == 0.);
        assert!((x[0] * 100. - (x[0] * 100.).round()).abs() < 1e-8);
        assert!(c.translate(a, b, 1.64, "z", 0.).unwrap()[1][2] > 0.);
        assert_eq!(c.translate(a, a, 1.64, "screen", 0.).unwrap()[1], [0.; 3]);
    }
    #[test]
    fn invalid_rays() {
        let c = Orbit::new([0., 0., 1., 1.]).unwrap();
        assert!(c.pixel([f64::NAN, 0.]).is_err());
        assert!(c.translate([0.5; 2], [0.5; 2], 1., "x", 0.).is_err());
        assert!(c.translate([0.5; 2], [0.5; 2], 0., "xy", 0.).is_err());
        assert!(Orbit::new([0.; 4]).is_err());
    }
}
