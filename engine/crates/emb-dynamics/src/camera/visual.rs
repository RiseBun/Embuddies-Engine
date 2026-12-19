//! Immutable triangle BVHs in link coordinates. Only the instance pose changes at each tick.
use super::{index::Tree, *};
struct Triangle {
    a: V,
    u: V,
    v: V,
    n: [V; 3],
    slot: usize,
}
impl Triangle {
    fn hit(&self, o: V, d: V) -> Option<(f64, V)> {
        let p = cross(d, self.v);
        let det = dot(self.u, p);
        if det.abs() < 1e-16 {
            return None;
        }
        let t = sub(o, self.a);
        let x = dot(t, p) / det;
        if !(0.0..=1.).contains(&x) {
            return None;
        }
        let q = cross(t, self.u);
        let y = dot(d, q) / det;
        if y < 0. || x + y > 1. {
            return None;
        }
        let z = dot(self.v, q) / det;
        if z <= 1e-6 {
            return None;
        }
        let n = add(
            mul(self.n[0], 1. - x - y),
            add(mul(self.n[1], x), mul(self.n[2], y)),
        );
        let n = mul(n, 1. / dot(n, n).max(1e-24).sqrt());
        Some((z, if dot(d, n) > 0. { mul(n, -1.) } else { n }))
    }
}
struct Group {
    link: Option<usize>,
    tree: Tree,
    tris: Vec<Triangle>,
}
pub(super) struct Instance<'a> {
    group: &'a Group,
    p: V,
    r: R,
}
impl Instance<'_> {
    pub fn hit(&self, o: V, d: V, limit: f64, any: bool) -> Option<(usize, f64, V)> {
        let o = self.r.map(|x| dot(x, sub(o, self.p)));
        let d = self.r.map(|x| dot(x, d));
        self.group
            .tree
            .hit(o, d, limit, any, |i| self.group.tris[i].hit(o, d))
            .map(|(i, t, n)| (self.group.tris[i].slot, t, rotate(self.r, n)))
    }
}
pub struct Rig {
    groups: Vec<Group>,
    pub(super) hidden: Vec<usize>,
    pub(super) count: usize,
}
pub struct Surface {
    pub link: Option<usize>,
    pub vertices: Vec<V>,
    pub faces: Vec<[usize; 3]>,
}
impl Rig {
    pub fn new(hidden: Vec<usize>, surfaces: Vec<Surface>) -> Result<Self, &'static str> {
        let count = surfaces.len();
        if count == 0
            || count > 1024
            || surfaces.iter().map(|s| s.faces.len()).sum::<usize>() > 1_000_000
        {
            return Err("visual budget exceeded");
        }
        let mut groups = std::collections::BTreeMap::<Option<usize>, Vec<Triangle>>::new();
        for (slot, s) in surfaces.into_iter().enumerate() {
            let tris = groups.entry(s.link).or_default();
            let before = tris.len();
            let mut normals = vec![[0.; 3]; s.vertices.len()];
            for face in &s.faces {
                if face.iter().any(|&i| i >= s.vertices.len()) {
                    return Err("bad face");
                }
                let [a, b, c] = face.map(|i| s.vertices[i]);
                let n = cross(sub(b, a), sub(c, a));
                let m = dot(n, n);
                if !m.is_finite() {
                    return Err("invalid visual mesh");
                }
                if m < 1e-28 {
                    continue;
                }
                for &i in face {
                    normals[i] = add(normals[i], mul(n, 1. / m.sqrt()))
                }
            }
            for ix in s.faces {
                let [a, b, c] = ix.map(|i| s.vertices[i]);
                let u = sub(b, a);
                let v = sub(c, a);
                let n = cross(u, v);
                let m = dot(n, n);
                if m < 1e-28 {
                    continue;
                }
                let face = mul(n, 1. / m.sqrt());
                let n = ix.map(|i| {
                    let a = normals[i];
                    let v = mul(a, 1. / dot(a, a).max(1e-24).sqrt());
                    if dot(face, v) > 0.83 {
                        v
                    } else {
                        face
                    }
                });
                tris.push(Triangle { a, u, v, n, slot });
            }
            if before == tris.len() {
                return Err("empty visual mesh");
            }
        }
        let groups = groups
            .into_iter()
            .map(|(link, tris)| {
                let bounds = tris
                    .iter()
                    .map(|t| {
                        let a = t.a;
                        let b = add(a, t.u);
                        let c = add(a, t.v);
                        (
                            std::array::from_fn(|k| a[k].min(b[k]).min(c[k])),
                            std::array::from_fn(|k| a[k].max(b[k]).max(c[k])),
                        )
                    })
                    .collect::<Vec<_>>();
                Group {
                    link,
                    tree: Tree::new(&bounds, (0..tris.len()).collect()),
                    tris,
                }
            })
            .collect();
        Ok(Self {
            groups,
            hidden,
            count,
        })
    }
    pub(super) fn pose(&self, w: &World) -> Result<Vec<Instance<'_>>, &'static str> {
        let frames = w.link_frames();
        self.groups
            .iter()
            .map(|group| {
                let (p, r) = match group.link {
                    Some(i) => *frames.get(i).ok_or("missing visual link")?,
                    None => ([0.; 3], ID),
                };
                Ok(Instance { group, p, r })
            })
            .collect()
    }
}
