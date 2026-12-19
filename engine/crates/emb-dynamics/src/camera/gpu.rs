//! 64-bit word layout consumed only by camera/kernel.rs. All offsets are word indices.
//! The geometry buffer is immutable. A new frame never contains triangle data.
use super::*;
pub fn geometry(rig: &visual::Rig) -> Vec<f64> {
    let mut a = Vec::new();
    for g in &rig.groups {
        g.tree.write(&mut a);
        for t in &g.tris {
            a.extend(t.a);
            a.extend(t.u);
            a.extend(t.v);
            for n in t.n {
                a.extend(n)
            }
            a.push(f64::from_bits(t.slot as u64));
        }
    }
    a
}
impl Camera {
    pub fn gpu_frame(
        &self,
        world: &World,
        colors: &[V],
        materials: Option<&[[f64; 2]]>,
        samples: usize,
        rig: Option<&visual::Rig>,
    ) -> Result<Vec<f64>, &'static str> {
        self.validate(world, colors, materials, 1, samples, rig)?;
        let shapes = world.shapes();
        let mut visible: Vec<_> = (0..shapes.len()).collect();
        let mut poses = vec![];
        if let Some(r) = rig {
            poses = r.pose(world)?;
            if r.hidden.iter().any(|&i| i >= world.part_count()) {
                return Err("invalid hidden part");
            }
            visible.retain(|&i| !r.hidden.contains(&world.part(i)));
        }
        let index = Index::new(&shapes, poses, visible);
        let mut a = vec![self.width as f64, self.height as f64];
        a.extend(self.intrinsics);
        a.extend(self.origin);
        for axis in self.axes {
            a.extend(axis)
        }
        a.extend([
            samples as f64,
            materials.is_some() as u8 as f64,
            world.part_count() as f64,
            shapes.len() as f64,
            index.tree.nodes.len() as f64,
            index.instances.len() as f64,
            0.,
            0.,
            0.,
        ]);
        debug_assert_eq!(a.len(), 27);
        index.tree.write(&mut a);
        a[24] = a.len() as f64;
        for (i, &rgb) in colors.iter().enumerate() {
            a.extend(rgb);
            a.extend(materials.map_or([0., 0.], |m| m[i]));
        }
        a[25] = a.len() as f64;
        let mut plane = a.len() + shapes.len() * 19;
        for (i, s) in shapes.iter().enumerate() {
            a.extend(s.p);
            for axis in s.r {
                a.extend(axis)
            }
            a.extend(s.half);
            let (kind, n) = match &s.hull {
                Some(h) => (if h.cylinder { 2. } else { 3. }, h.planes.len()),
                None => (if s.sphere { 1. } else { 0. }, 0),
            };
            a.extend([kind, plane as f64, n as f64, world.part(i) as f64]);
            plane += n * 4;
        }
        for s in &shapes {
            if let Some(h) = &s.hull {
                for &(n, z) in &h.planes {
                    a.extend(n);
                    a.push(z);
                }
            }
        }
        // Lighting table directly follows the last hull plane. Poses share
        // the same local triangle coordinates and differ only by rigid pose.
        if materials.is_some() {
            let table = a.len();
            a.resize(table + shapes.len() + 1, 0.);
            for (i, s) in shapes.iter().enumerate() {
                a[table + i] = a.len() as f64;
                if let Some(h) = &s.hull {
                    a.extend_from_slice(h.lighting());
                }
            }
            a[table + shapes.len()] = a.len() as f64;
        }
        a[26] = a.len() as f64;
        let mut bounds = vec![];
        let mut offset = 0usize;
        for inst in &index.instances {
            let root = &inst.group.tree.nodes[0];
            let center = add(inst.p, rotate(inst.r, mul(add(root.lo, root.hi), 0.5)));
            let h = mul(sub(root.hi, root.lo), 0.5);
            let radius = std::array::from_fn(|k| dot(h, inst.r.map(|v| v[k].abs())));
            bounds.push((sub(center, radius), add(center, radius)));
            a.extend(inst.p);
            for axis in inst.r {
                a.extend(axis)
            }
            a.extend([
                inst.group.tree.nodes.len() as f64,
                inst.group.tris.len() as f64,
                offset as f64,
            ]);
            offset += inst.group.tree.nodes.len() * 8 + inst.group.tris.len() * 19;
        }
        index::Tree::new(&bounds, (0..bounds.len()).collect()).write(&mut a);
        Ok(a)
    }
}
