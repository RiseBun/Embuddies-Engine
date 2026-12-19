//! One pixel per CUDA thread. All pointers refer to private Rust-created buffers.
//! See gpu.rs for layout. Geometry uses the same 64-bit Node and Triangle ABI.
use crate::{add, cross, dot, mul, root64, rotate, sub, trig, R, V};
use core::arch::asm;
#[path = "paint.rs"]
mod paint;
#[path = "rays.rs"]
mod rays;
use rays::{intersect, traverse, Node, Triangle};
const _: () =
    assert!(core::mem::size_of::<Node>() == 64 && core::mem::size_of::<Triangle>() == 152);
struct Hull<'a> {
    cylinder: bool,
    planes: &'a [[f64; 4]],
}
struct Shape<'a> {
    p: V,
    r: R,
    half: V,
    sphere: bool,
    hull: Option<Hull<'a>>,
}
fn exp2(x: f32) -> f64 {
    let r: f32;
    unsafe { asm!("ex2.approx.f32 {}, {};",out(reg32)r,in(reg32)x,options(pure,nomem,nostack)) };
    r as f64
}
fn exponential(x: f64) -> f64 {
    exp2((x * core::f64::consts::LOG2_E) as f32)
}
fn pow(v: f64, e: f64) -> f64 {
    if v == 0. {
        return 0.;
    }
    let r: f32;
    unsafe {
        asm!("lg2.approx.f32 {}, {};",out(reg32)r,in(reg32)v as f32,options(pure,nomem,nostack))
    };
    exp2(r * e as f32)
}
struct Index<'a> {
    a: &'a [f64],
    geometry: &'a [f64],
}
fn vec3(a: &[f64], i: usize) -> V {
    [a[i], a[i + 1], a[i + 2]]
}
fn mat(a: &[f64], i: usize) -> R {
    [vec3(a, i), vec3(a, i + 3), vec3(a, i + 6)]
}
// The caller checks the byte length and alignment via typed word slices.
// These repr(C) types contain only f64 / usize fields, all bit patterns valid.
fn nodes(a: &[f64], n: usize) -> &[Node] {
    let words = &a[..n * 8];
    unsafe { core::slice::from_raw_parts(words.as_ptr().cast(), n) }
}
impl Index<'_> {
    fn shape(&self, i: usize) -> Shape<'_> {
        let a = self.a;
        let k = a[25] as usize + 19 * i;
        let kind = a[k + 15] as usize;
        let hull = if kind > 1 {
            let first = a[k + 16] as usize;
            let n = a[k + 17] as usize;
            let w = &a[first..first + 4 * n];
            Some(Hull {
                cylinder: kind == 2,
                planes: unsafe { core::slice::from_raw_parts(w.as_ptr().cast(), n) },
            })
        } else {
            None
        };
        Shape {
            p: vec3(a, k),
            r: mat(a, k + 3),
            half: vec3(a, k + 12),
            sphere: kind == 1,
            hull,
        }
    }
    #[inline(never)]
    fn hit(&self, o: V, d: V, mut limit: f64, any: bool) -> Option<(usize, f64, V)> {
        let a = self.a;
        let mut best = traverse(nodes(&a[27..], a[22] as usize), o, d, limit, any, |i| {
            intersect(&self.shape(i), o, d)
        });
        if let Some((_, t, _)) = best {
            if any {
                return best;
            }
            limit = t;
        }
        let num = a[23] as usize;
        if num == 0 {
            return best;
        }
        let start = a[26] as usize;
        let top = nodes(&a[start + num * 15..], num * 2 - 1);
        let mut chosen = usize::MAX;
        let mut distance = limit;
        traverse(top, o, d, limit, any, |i| {
            let k = start + i * 15;
            let bank = &self.geometry[a[k + 14] as usize..];
            let p = vec3(a, k);
            let r = mat(a, k + 3);
            let u = r.map(|x| dot(x, sub(o, p)));
            let v = r.map(|x| dot(x, d));
            let n = a[k + 12] as usize;
            let m = a[k + 13] as usize;
            let bvh = nodes(bank, n);
            let words = &bank[n * 8..n * 8 + m * 19];
            let tris: &[Triangle] =
                unsafe { core::slice::from_raw_parts(words.as_ptr().cast(), m) };
            let (j, t, normal) = traverse(bvh, u, v, limit, any, |j| tris[j].hit(u, v))?;
            if t < distance || (t == distance && chosen != usize::MAX && i < chosen) {
                chosen = i;
                distance = t;
                best = Some((a[21] as usize + tris[j].slot, t, rotate(r, normal)));
            }
            Some((t, normal))
        });
        best
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn camera_pixel(
    frame: *const f64,
    flen: usize,
    geometry: *const f64,
    glen: usize,
    out: *mut u8,
    base: u32,
    batch: u32,
) {
    let tid: u32;
    let block: u32;
    let size: u32;
    asm!("mov.u32 {}, %tid.x;",out(reg32)tid);
    asm!("mov.u32 {}, %ctaid.x;",out(reg32)block);
    asm!("mov.u32 {}, %ntid.x;",out(reg32)size);
    let i = (base + block * size + tid) as usize;
    let views = core::slice::from_raw_parts(frame, flen);
    let width = (views[0] as usize).max(1);
    let pixels = (width * views[1] as usize).max(1);
    let count = pixels * batch as usize;
    if i >= count {
        return;
    }
    let stride = flen / (batch as usize).max(1);
    let start = i / pixels * stride;
    let a = &views[start..start + stride];
    let tree = Index {
        a,
        geometry: core::slice::from_raw_parts(geometry, glen),
    };
    let o = vec3(a, 6);
    let x = (i % width) as f64;
    let y = ((i % pixels) / width) as f64;
    let (id, z, n, rgb) = paint::resolve(
        if a[19] > 0. { a[18] as usize } else { 1 },
        i % pixels,
        |sx, sy, samples, seed| {
            let d = rotate(
                mat(a, 9),
                [(x + sx - a[4]) / a[2], (y + sy - a[5]) / a[3], 1.],
            );
            if let Some((idx, t, n)) = tree.hit(o, d, f64::INFINITY, false) {
                let count = a[21] as usize;
                let j = if idx < count {
                    a[a[25] as usize + idx * 19 + 18] as usize
                } else {
                    a[20] as usize + (idx - count)
                };
                let p = add(add(o, mul(d, t)), mul(n, 1e-6));
                let k = a[24] as usize + 5 * j;
                let color = vec3(a, k);
                let rgb = if a[19] > 0. {
                    let light_n = if idx < count {
                        let last = a[25] as usize + (count - 1) * 19;
                        let table = a[last + 16] as usize + 4 * (a[last + 17] as usize);
                        let data = &a[a[table + idx] as usize..a[table + idx + 1] as usize];
                        rays::lighting_normal(&tree.shape(idx), add(o, mul(d, t)), n, data)
                    } else {
                        n
                    };
                    paint::Paint::new(color, [a[k + 3], a[k + 4]])
                        .shade(&tree, p, light_n, d, samples, seed)
                } else {
                    let sun = [-0.48, -0.36, 0.8];
                    let mut l = dot(n, sun).max(0.);
                    if l > 0. && tree.hit(p, sun, f64::INFINITY, true).is_some() {
                        l = 0.
                    }
                    let gain = 0.22 + 0.08 * n[2] + 0.7 * l;
                    color.map(|c| (255. * pow(c * gain, 1. / 2.2) + 0.5) as u8)
                };
                ((j + 1) as u16, t, n, rgb)
            } else {
                (0, 0., [0.; 3], [22, 26, 32])
            }
        },
    );
    let z = z as f32;
    // Consecutive planes allow one synchronous copy without host-side deinterleaving.
    out.add(i * 4).cast::<f32>().write(z);
    for k in 0..3 {
        out.add(4 * count + 12 * i + k * 4)
            .cast::<f32>()
            .write(n[k] as f32);
        out.add(18 * count + 3 * i + k).write(rgb[k]);
    }
    out.add(16 * count + 2 * i).cast::<u16>().write(id);
}
