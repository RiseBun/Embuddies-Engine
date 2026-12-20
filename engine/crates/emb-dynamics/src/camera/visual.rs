//! Immutable triangle BVHs in link coordinates. Only the instance pose changes at each tick.
use super::rays::Triangle;
use super::{index::Tree, *};
use std::sync::Arc;
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Anchor {
    Fixed,
    Joint(usize),
    // Ordinal in the seven-coordinate replay blocks, not a collider index.
    Free(usize),
}
pub(super) struct Group {
    anchor: Anchor,
    pub(super) tree: Tree,
    pub(super) tris: Vec<Triangle>,
}
pub(super) struct Instance<'a> {
    pub(super) group: &'a Group,
    pub(super) p: V,
    pub(super) r: R,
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
    pub(super) groups: Vec<Arc<Group>>,
    pub(super) hidden: Vec<usize>,
    pub(super) count: usize,
}
pub struct Surface {
    pub link: Option<usize>,
    pub vertices: Vec<V>,
    pub faces: Vec<[usize; 3]>,
}
// Connect corners only across a smooth, consistently oriented manifold edge.
// Weight by the interior angle so splitting a quad along either diagonal
// contributes the same normal. Hard rims and detached sheets stay separate.
fn root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}
fn next(i: usize) -> usize {
    if i % 3 == 2 {
        i - 2
    } else {
        i + 1
    }
}
fn smooth(s: &Surface, faces: &[V]) -> Vec<V> {
    let n = 3 * s.faces.len();
    let mut parent: Vec<_> = (0..n).collect();
    let vertex = |i: usize| s.faces[i / 3][i % 3];
    let key = |i: &usize| {
        let (a, b) = (vertex(*i), vertex(next(*i)));
        (a.min(b), a.max(b))
    };
    let mut edges: Vec<_> = (0..n).collect();
    edges.sort_unstable_by_key(key);
    for group in edges.chunk_by(|a, b| key(a) == key(b)) {
        if let &[i, j] = group {
            if vertex(i) != vertex(next(j)) || dot(faces[i / 3], faces[j / 3]) < 0.83 {
                continue;
            }
            for (a, b) in [(i, next(j)), (next(i), j)] {
                let x = root(&mut parent, a);
                let y = root(&mut parent, b);
                parent[x] = y;
            }
        }
    }
    drop(edges);
    let mut summed = vec![[0.; 3]; n];
    for i in 0..n {
        let j = next(i);
        let p = s.vertices[vertex(i)];
        let u = sub(s.vertices[vertex(j)], p);
        let v = sub(s.vertices[vertex(next(j))], p);
        let c = cross(u, v);
        let angle = dot(c, c).sqrt().atan2(dot(u, v));
        let r = root(&mut parent, i);
        summed[r] = add(summed[r], mul(faces[i / 3], angle));
    }
    for i in 0..n {
        let r = root(&mut parent, i);
        if i == r {
            let a = summed[i];
            summed[i] = mul(a, 1. / dot(a, a).max(1e-24).sqrt());
        }
    }
    for i in 0..n {
        let a = summed[parent[i]];
        let f = faces[i / 3];
        summed[i] = if dot(a, f) > 0.83 { a } else { f };
    }
    summed
}
impl Rig {
    pub fn new(hidden: Vec<usize>, surfaces: Vec<Surface>) -> Result<Self, &'static str> {
        Self::mounted(hidden, surfaces, &[], None)
    }
    /// Extend a cached scene rig with an independent set of surfaces. Each
    /// free mount is (local surface slot, free-body ordinal).
    pub fn mounted(
        mut hidden: Vec<usize>,
        surfaces: Vec<Surface>,
        free: &[(usize, usize)],
        base: Option<&Self>,
    ) -> Result<Self, &'static str> {
        let first = base.map_or(0, |b| b.count);
        let count = first + surfaces.len();
        let existing = base.map_or(0, |b| b.groups.iter().map(|g| g.tris.len()).sum::<usize>());
        if surfaces.is_empty()
            || count > 1024
            || existing + surfaces.iter().map(|s| s.faces.len()).sum::<usize>() > 1_000_000
        {
            return Err("visual budget exceeded");
        }
        let mut anchors: Vec<_> = surfaces
            .iter()
            .map(|s| s.link.map_or(Anchor::Fixed, Anchor::Joint))
            .collect();
        for &(slot, ordinal) in free {
            let anchor = anchors.get_mut(slot).ok_or("missing visual surface")?;
            if *anchor != Anchor::Fixed {
                return Err("duplicate visual mount");
            }
            *anchor = Anchor::Free(ordinal);
        }
        let mut groups = std::collections::BTreeMap::<Anchor, Vec<Triangle>>::new();
        for (local, s) in surfaces.into_iter().enumerate() {
            let slot = first + local;
            let tris = groups.entry(anchors[local]).or_default();
            let before = tris.len();
            let mut faces = Vec::with_capacity(s.faces.len());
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
                faces.push(if m < 1e-28 {
                    [0.; 3]
                } else {
                    mul(n, 1. / m.sqrt())
                });
            }
            let corners = smooth(&s, &faces);
            for (index, ix) in s.faces.into_iter().enumerate() {
                let [a, b, c] = ix.map(|i| s.vertices[i]);
                let u = sub(b, a);
                let v = sub(c, a);
                let n = cross(u, v);
                let m = dot(n, n);
                if m < 1e-28 {
                    continue;
                }
                let n = std::array::from_fn(|k| corners[index * 3 + k]);
                tris.push(Triangle { a, u, v, n, slot });
            }
            if before == tris.len() {
                return Err("empty visual mesh");
            }
        }
        let extra = groups.into_iter().map(|(anchor, tris)| {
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
            Arc::new(Group {
                anchor,
                tree: Tree::new(&bounds, (0..tris.len()).collect()),
                tris,
            })
        });
        let mut groups = Vec::new();
        if let Some(b) = base {
            groups.extend(b.groups.iter().cloned());
            hidden.extend_from_slice(&b.hidden);
            hidden.sort_unstable();
            hidden.dedup();
        }
        groups.extend(extra);
        Ok(Self {
            groups,
            hidden,
            count,
        })
    }
    /// Current world-space bounds, in visual surface order.
    pub fn surface_bounds(&self, w: &World) -> Result<Vec<[V; 2]>, &'static str> {
        let mut bounds = vec![[[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]]; self.count];
        for inst in self.pose(w)? {
            for t in &inst.group.tris {
                let b = &mut bounds[t.slot];
                for local in [t.a, add(t.a, t.u), add(t.a, t.v)] {
                    for (k, x) in add(inst.p, rotate(inst.r, local)).into_iter().enumerate() {
                        b[0][k] = b[0][k].min(x);
                        b[1][k] = b[1][k].max(x);
                    }
                }
            }
        }
        Ok(bounds)
    }
    pub(super) fn pose(&self, w: &World) -> Result<Vec<Instance<'_>>, &'static str> {
        let frames = w.link_frames();
        let free: Vec<_> = w.bodies().iter().filter(|b| b.mass > 0.).collect();
        self.groups
            .iter()
            .map(|group| {
                let (p, r) = match group.anchor {
                    Anchor::Joint(i) => *frames.get(i).ok_or("missing visual link")?,
                    Anchor::Fixed => ([0.; 3], ID),
                    Anchor::Free(i) => {
                        let b = free.get(i).ok_or("missing visual free body")?;
                        (b.p, crate::contact::basis(b.quat))
                    }
                };
                Ok(Instance { group, p, r })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cylindrical_rim_keeps_sharp_cap_and_radial_side_normals() {
        let mut vertices = vec![[0., 0., 1.]];
        let mut faces = vec![];
        for i in 0..32 {
            let (y, x) = (i as f64 * std::f64::consts::PI / 16.).sin_cos();
            vertices.extend([[x, y, 1.], [x, y, 0.]]);
            let a = 2 * i + 1;
            let b = 2 * ((i + 1) % 32) + 1;
            faces.extend([[0, a, b], [a, a + 1, b], [b, a + 1, b + 1]]);
        }
        let rig = Rig::new(
            vec![],
            vec![Surface {
                link: None,
                vertices,
                faces,
            }],
        )
        .unwrap();
        for group in rig.groups[0].tris.chunks_exact(3) {
            for n in group[0].n {
                assert!(n[2] > 0.999999)
            }
            for tri in &group[1..] {
                for (p, n) in [tri.a, add(tri.a, tri.u), add(tri.a, tri.v)]
                    .into_iter()
                    .zip(tri.n)
                {
                    assert!(
                        (p[0] - n[0]).abs() < 1e-10
                            && (p[1] - n[1]).abs() < 1e-10
                            && n[2].abs() < 1e-10
                    );
                }
            }
        }
    }
}
