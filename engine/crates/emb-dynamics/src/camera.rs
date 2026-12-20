//! Deterministic pinhole sensor. The optical axis measures depth, not ray length.
use crate::{collision::Shape, contact::World, *};
pub mod orbit;
mod rays;
use rays::intersect;
pub(crate) fn ray_distance(shape: &Shape, origin: V, dir: V) -> Option<f64> {
    intersect(shape, origin, dir).map(|x| x.0)
}
pub mod gpu;
mod index;
mod paint;
pub mod visual;
use index::Index;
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
impl Image {
    /// Small edge-aware RGB resolve on host, shared by CPU and CUDA readback.
    /// Never combine worlds or change the center ray's sensor planes.
    pub fn finish_studio(&mut self, width: usize, height: usize) {
        if width < 3 || height < 3 {
            return;
        }
        let src = &self.rgb;
        let mut dst = src.clone();
        let z = |i: usize| f32::from_le_bytes(self.depth[i * 4..i * 4 + 4].try_into().unwrap());
        for base in (0..src.len() / 3).step_by(width * height) {
            for y in 1..height - 1 {
                for x in 1..width - 1 {
                    let i = base + y * width + x;
                    if z(i) == 0. {
                        continue;
                    }
                    let rgb =
                        |j: usize| [src[j * 3], src[j * 3 + 1], src[j * 3 + 2]].map(f32::from);
                    let center = rgb(i);
                    let mut total = 2.;
                    let mut sums = center.map(|c| 2. * c);
                    for j in [
                        i - width - 1,
                        i - width,
                        i - width + 1,
                        i - 1,
                        i + 1,
                        i + width - 1,
                        i + width,
                        i + width + 1,
                    ] {
                        if self.ids[i * 2..i * 2 + 2] != self.ids[j * 2..j * 2 + 2]
                            || self.normals[i * 12..i * 12 + 12]
                                != self.normals[j * 12..j * 12 + 12]
                            || (z(i) - z(j)).abs() > 0.02 * z(i)
                        {
                            continue;
                        }
                        let c = rgb(j);
                        let delta = (c[0] - center[0])
                            .abs()
                            .max((c[1] - center[1]).abs())
                            .max((c[2] - center[2]).abs());
                        let w = 1. / (1. + (delta / 22.).powi(4));
                        total += w;
                        for k in 0..3 {
                            sums[k] += w * c[k];
                        }
                    }
                    for k in 0..3 {
                        dst[3 * i + k] = (sums[k] / total).round() as u8;
                    }
                }
            }
        }
        self.rgb = dst;
    }
}
impl Camera {
    pub fn render(&self, world: &World, colors: &[V]) -> Result<Image, &'static str> {
        self.capture(world, colors, None, 1, 1, None)
    }
    fn validate(
        &self,
        world: &World,
        colors: &[V],
        materials: Option<&[[f64; 2]]>,
        workers: usize,
        samples: usize,
        rig: Option<&visual::Rig>,
    ) -> Result<(), &'static str> {
        let [fx, fy, _, _] = self.intrinsics;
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
            || colors.len() != world.part_count() + rig.map_or(0, |r| r.count)
            || colors.len() > 65535
            || colors.iter().flatten().any(|x| !(0.0..=1.).contains(x))
        {
            return Err("invalid camera or colors");
        }
        if !(1..=32).contains(&workers) || !(1..=16).contains(&samples) {
            return Err("invalid camera workers or shadow samples");
        }
        if let Some(m) = materials {
            if m.len() != colors.len() || m.iter().flatten().any(|x| !(0.0..=1.).contains(x)) {
                return Err("invalid material");
            }
        }
        Ok(())
    }
    pub fn capture(
        &self,
        world: &World,
        colors: &[V],
        materials: Option<&[[f64; 2]]>,
        workers: usize,
        samples: usize,
        rig: Option<&visual::Rig>,
    ) -> Result<Image, &'static str> {
        self.validate(world, colors, materials, workers, samples, rig)?;
        let [fx, fy, cx, cy] = self.intrinsics;
        let paints = materials.map(|m| {
            colors
                .iter()
                .zip(m)
                .map(|(&rgb, &mr)| paint::Paint::new(rgb, mr))
                .collect::<Vec<_>>()
        });
        let shapes = world.shapes();
        let mut ids: Vec<_> = (0..shapes.len()).map(|j| world.part(j)).collect();
        let mut visible: Vec<_> = (0..shapes.len()).collect();
        let mut instances = vec![];
        if let Some(r) = rig {
            instances = r.pose(world)?;
            if r.hidden.iter().any(|&i| i >= world.part_count()) {
                return Err("invalid hidden part");
            }
            visible.retain(|&i| !r.hidden.contains(&ids[i]));
            ids.extend(world.part_count()..colors.len());
        }
        let tree = Index::new(&shapes, instances, visible);
        let sun = [-0.48, -0.36, 0.8];
        let stripe = |rows: std::ops::Range<usize>| {
            let count = self.width * rows.len();
            let mut image = Image {
                rgb: Vec::with_capacity(count * 3),
                depth: Vec::with_capacity(count * 4),
                ids: Vec::with_capacity(count * 2),
                normals: Vec::with_capacity(count * 12),
            };
            for y in rows {
                for x in 0..self.width {
                    let (id, z, normal, rgb) = paint::resolve(
                        if paints.is_some() { samples } else { 1 },
                        y * self.width + x,
                        |sx, sy, samples, seed| {
                            let d = rotate(
                                self.axes,
                                [(x as f64 + sx - cx) / fx, (y as f64 + sy - cy) / fy, 1.],
                            );
                            if let Some((i, z, n)) = tree.hit(self.origin, d, f64::INFINITY, false)
                            {
                                let part = ids[i];
                                let point = add(add(self.origin, mul(d, z)), mul(n, 1e-6));
                                let rgb = if let Some(mat) = &paints {
                                    let light_n = if let Some(s) = shapes.get(i) {
                                        let data =
                                            s.hull.as_ref().map_or(&[][..], |h| h.lighting());
                                        rays::lighting_normal(
                                            s,
                                            add(self.origin, mul(d, z)),
                                            n,
                                            data,
                                        )
                                    } else {
                                        n
                                    };
                                    mat[part].shade(&tree, point, light_n, d, samples, seed)
                                } else {
                                    let mut light = dot(n, sun).max(0.);
                                    if light > 0.
                                        && tree.hit(point, sun, f64::INFINITY, true).is_some()
                                    {
                                        light = 0.;
                                    }
                                    let gain = 0.22 + 0.08 * n[2] + 0.7 * light;
                                    colors[part]
                                        .map(|v| (255. * (v * gain).powf(1. / 2.2)).round() as u8)
                                };
                                ((part + 1) as u16, z, n, rgb)
                            } else {
                                (0, 0., [0.; 3], [22, 26, 32])
                            }
                        },
                    );
                    image.rgb.extend(rgb);
                    image.depth.extend((z as f32).to_le_bytes());
                    image.ids.extend(id.to_le_bytes());
                    for n in normal {
                        image.normals.extend((n as f32).to_le_bytes());
                    }
                }
            }
            image
        };
        let finish = |mut image: Image| {
            if paints.is_some() && samples >= 10 {
                image.finish_studio(self.width, self.height);
            }
            image
        };
        if workers == 1 || self.height == 1 {
            return Ok(finish(stripe(0..self.height)));
        }
        std::thread::scope(|scope| {
            let rows = self.height.div_ceil(workers);
            let mut tasks = Vec::new();
            for start in (0..self.height).step_by(rows) {
                let render = &stripe;
                let end = (start + rows).min(self.height);
                tasks.push(
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || render(start..end))
                        .map_err(|_| "render thread unavailable")?,
                );
            }
            let count = self.width * self.height;
            let mut image = Image {
                rgb: Vec::with_capacity(count * 3),
                depth: Vec::with_capacity(count * 4),
                ids: Vec::with_capacity(count * 2),
                normals: Vec::with_capacity(count * 12),
            };
            for job in tasks {
                let chunk = job.join().map_err(|_| "render worker failed")?;
                image.rgb.extend(chunk.rgb);
                image.depth.extend(chunk.depth);
                image.ids.extend(chunk.ids);
                image.normals.extend(chunk.normals);
            }
            Ok(finish(image))
        })
    }
}
