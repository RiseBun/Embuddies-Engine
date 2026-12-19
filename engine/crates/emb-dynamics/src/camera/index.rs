//! Stackless depth-first BVH shared by all threads for a single observation.
//! Stable collider indices break equal-depth ties independently of traversal.
use super::rays::{traverse, Node};
use super::{intersect, Shape, V};
pub(super) struct Tree {
    pub(super) nodes: Vec<Node>,
}
impl Tree {
    pub(super) fn write(&self, a: &mut Vec<f64>) {
        for n in &self.nodes {
            a.extend(n.lo);
            a.extend(n.hi);
            a.push(f64::from_bits(n.end as u64));
            a.push(f64::from_bits(n.leaf as u64));
        }
    }
    pub fn new(bounds: &[(V, V)], mut ids: Vec<usize>) -> Self {
        let mut tree = Self {
            nodes: Vec::with_capacity(ids.len() * 2),
        };
        if !ids.is_empty() {
            tree.build(bounds, &mut ids);
        }
        tree
    }
    fn build(&mut self, bounds: &[(V, V)], ids: &mut [usize]) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &i in ids.iter() {
            let (a, b) = bounds[i];
            for k in 0..3 {
                let eps = 1e-9 * (1. + a[k].abs() + b[k].abs());
                lo[k] = lo[k].min(a[k] - eps);
                hi[k] = hi[k].max(b[k] + eps);
            }
        }
        let center = |i: usize, k: usize| bounds[i].0[k] + bounds[i].1[k];
        let slot = self.nodes.len();
        self.nodes.push(Node {
            lo,
            hi,
            end: slot + 1,
            leaf: if ids.len() == 1 { ids[0] } else { usize::MAX },
        });
        if ids.len() > 1 {
            let k = (0..3)
                .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
                .unwrap();
            let mid = ids.len() / 2;
            ids.select_nth_unstable_by(mid, |&a, &b| {
                center(a, k).total_cmp(&center(b, k)).then(a.cmp(&b))
            });
            self.build(bounds, &mut ids[..mid]);
            self.build(bounds, &mut ids[mid..]);
            self.nodes[slot].end = self.nodes.len();
        }
    }
    pub fn hit(
        &self,
        o: V,
        d: V,
        limit: f64,
        any: bool,
        hit: impl Fn(usize) -> Option<(f64, V)>,
    ) -> Option<(usize, f64, V)> {
        traverse(&self.nodes, o, d, limit, any, hit)
    }
}
pub(super) struct Index<'a> {
    pub(super) tree: Tree,
    shapes: &'a [Shape],
    pub(super) instances: Vec<super::visual::Instance<'a>>,
}
impl<'a> Index<'a> {
    pub fn new(
        shapes: &'a [Shape],
        instances: Vec<super::visual::Instance<'a>>,
        visible: Vec<usize>,
    ) -> Self {
        let bounds = shapes
            .iter()
            .map(|s| {
                let e = std::array::from_fn(|k| {
                    if s.sphere {
                        s.half[0]
                    } else {
                        (0..3).map(|a| s.r[a][k].abs() * s.half[a]).sum::<f64>()
                    }
                });
                (super::sub(s.p, e), super::add(s.p, e))
            })
            .collect::<Vec<_>>();
        Self {
            tree: Tree::new(&bounds, visible),
            shapes,
            instances,
        }
    }
    pub fn hit(&self, o: V, d: V, mut limit: f64, any: bool) -> Option<(usize, f64, V)> {
        let mut best = self
            .tree
            .hit(o, d, limit, any, |i| intersect(&self.shapes[i], o, d));
        if let Some((_, t, _)) = best {
            if any {
                return best;
            }
            limit = t;
        }
        for inst in &self.instances {
            if let Some((j, t, n)) = inst.hit(o, d, limit, any) {
                limit = t;
                best = Some((self.shapes.len() + j, t, n));
                if any {
                    break;
                }
            }
        }
        best
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_linear_including_ties_and_interior() {
        let mut shapes: Vec<_> = (0..40)
            .map(|i| Shape {
                p: [(i % 7) as f64 - 3., (i / 7) as f64 - 2., 0.],
                r: [[0.6, 0.8, 0.], [-0.8, 0.6, 0.], [0., 0., 1.]],
                half: [0.4, 0.2, 0.6],
                sphere: i % 2 == 1,
                hull: None,
            })
            .collect();
        shapes.push(shapes[0].clone());
        let tree = Index::new(&shapes, vec![], (0..shapes.len()).collect());
        for o in [[0., 0., 3.], [0., 0., 0.], [-3., -2., 2.]] {
            for x in -20..=20 {
                for y in -20..=20 {
                    let d = [x as f64 / 12., y as f64 / 12., -1.];
                    let v = shapes
                        .iter()
                        .enumerate()
                        .filter_map(|(i, s)| intersect(s, o, d).map(|(t, n)| (i, t, n)))
                        .min_by(|a, b| a.1.total_cmp(&b.1));
                    assert_eq!(tree.hit(o, d, f64::INFINITY, false), v);
                    assert_eq!(
                        tree.hit(o, d, 0.8, true).is_some(),
                        v.is_some_and(|q| q.1 < 0.8)
                    );
                }
            }
        }
    }
}
