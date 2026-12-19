//! Rolling-ball bevel of a closed convex polyhedron. Offset the supporting
//! planes inward, then sample the spherical normal cone of each inset corner.
use super::*;
pub(crate) fn bevel((v, f): Mesh, radius: f64, segments: usize) -> Result<Mesh, String> {
    if !(1..=8).contains(&segments)
        || !radius.is_finite()
        || radius <= 0.
        || v.len() > 4096
        || f.len() > 8192
    {
        return Err("expected positive bevel radius, 1..8 segments and a bounded mesh".into());
    }
    // The recursive recipe builder validates indices and winding before this call.
    let center = mean(&v);
    let v: Vec<_> = v.iter().map(|&p| sub(p, center)).collect();
    // Match hull classification to the vertex weld scale. Nearly coplanar
    // points produced by the offset solve must stay on the same face.
    const REL: f64 = 1e-9;
    let eps = v.iter().map(|&p| norm(p)).fold(0., f64::max) * REL;
    if radius <= eps {
        return Err("bevel below mesh tolerance".into());
    }
    let mut planes: Vec<(V, f64)> = vec![];
    for t in f {
        let [a, b, c] = t.map(|i| v[i]);
        let n = cross(sub(b, a), sub(c, a));
        if norm(n) <= eps * eps {
            return Err("degenerate bevel face".into());
        }
        let n = scale(n, norm(n).recip());
        let h = dot(n, a);
        if v.iter().any(|&p| dot(n, p) > h + eps) {
            return Err("bevel requires a convex solid; bevel operands before subtraction".into());
        }
        if !planes.iter().any(|&(m, _)| norm(sub(n, m)) < 1e-9) {
            planes.push((n, h - radius));
            if planes.len() > 64 {
                return Err("bevel supports up to 64 distinct planes".into());
            }
        }
    }
    let mut budget = 65536usize;
    let mut corners = vec![];
    let mut points = vec![];
    let mut used = vec![false; planes.len()];
    // Each feasible plane triple spans a spherical triangle. At a non-simple
    // vertex their union covers the entire cone. Weld coincident samples.
    for (i, &(a, x)) in planes.iter().enumerate() {
        for (j, &(b, y)) in planes[..i].iter().enumerate() {
            for (k, &(c, z)) in planes[..j].iter().enumerate() {
                let [bc, ca, ab] = [cross(b, c), cross(c, a), cross(a, b)];
                let det = dot(a, bc);
                if det.abs() < 1e-10 {
                    continue;
                }
                let mut p = std::array::from_fn(|l| (x * bc[l] + y * ca[l] + z * ab[l]) / det);
                // Refine the intersection against the original three planes.
                for _ in 0..2 {
                    let [u, v, w] = [x - dot(a, p), y - dot(b, p), z - dot(c, p)];
                    p = std::array::from_fn(|l| p[l] + (u * bc[l] + v * ca[l] + w * ab[l]) / det);
                }
                if planes.iter().any(|&(n, h)| dot(n, p) > h + eps) {
                    continue;
                }
                for l in [i, j, k] {
                    used[l] = true;
                }
                let idx = insert(&mut corners, p, eps);
                for u in 0..=segments {
                    for w in 0..=segments - u {
                        let t = segments - u - w;
                        // Adjacent planes of an already finely tessellated curve
                        // need no intermediate samples along their short arc.
                        if (u * w > 0 && dot(a, b) > 0.98)
                            || (w * t > 0 && dot(b, c) > 0.98)
                            || (t * u > 0 && dot(c, a) > 0.98)
                        {
                            continue;
                        }
                        budget = budget
                            .checked_sub(1)
                            .ok_or("bevel sample budget exceeded")?;
                        let dir = std::array::from_fn(|l| {
                            a[l] * u as f64 + b[l] * w as f64 + c[l] * t as f64
                        });
                        let q = sub(corners[idx], scale(dir, -radius / norm(dir)));
                        insert(&mut points, q, eps);
                        if points.len() > 512 {
                            return Err(
                                "bevel exceeds 512 collision vertices; reduce segments or sectors"
                                    .into(),
                            );
                        }
                    }
                }
            }
        }
    }
    if used.contains(&false) || crate::hull::with_tolerance(corners, REL).is_err() {
        return Err("bevel radius collapses the core or removes a face".into());
    }
    let points: Vec<_> = points
        .into_iter()
        .map(|p| sub(p, scale(center, -1.)))
        .collect();
    // Tiny slivers can make the incremental hull sensitive to coplanarity.
    // Retry classification only, never edit coordinates. Validate all original
    // samples against every supporting plane at collision partition precision.
    let mut lo = points[0];
    let mut hi = lo;
    for p in &points {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let bound = norm(sub(hi, lo)) * 1e-10;
    for tol in [REL, REL / 10., REL / 100., REL * 4.] {
        let Ok((v, f)) = crate::hull::with_tolerance(points.clone(), tol) else {
            continue;
        };
        if f.iter().all(|t| {
            let [a, b, c] = t.map(|i| v[i]);
            let n = cross(sub(b, a), sub(c, a));
            let n = scale(n, 1. / norm(n));
            points.iter().all(|&p| dot(n, p) <= dot(n, a) + bound)
        }) {
            return Ok((v, f));
        }
    }
    Err("unstable bevel facets; simplify source or change radius".into())
}

#[cfg(test)]
mod tests {
    use crate::{partition::decompose, recipe::recipe, solid::moments};
    fn rounded(radius: f64, n: usize) -> Result<super::Mesh, String> {
        recipe(
            serde_json::json!({"kind":"bevel","radius":radius,"segments":n,
            "source":{"kind":"box","size":[2,2,2]}})
            .to_string()
            .as_bytes(),
        )
    }
    #[test]
    fn converges_from_inside() {
        let r = 0.25;
        let a = 2. - 2. * r;
        let pi = std::f64::consts::PI;
        let exact = a * a * a + 6. * a * a * r + 3. * pi * a * r * r + 4. * pi * r * r * r / 3.;
        let mut prev = 0.;
        for n in [1, 2, 4, 8] {
            let m = rounded(r, n).unwrap();
            let volume = moments(m.clone()).unwrap().0;
            assert!(prev < volume && volume < exact);
            assert_eq!(decompose(m).unwrap().len(), 1);
            prev = volume;
        }
        assert!((prev - exact).abs() < 0.01);
    }
    #[test]
    fn reject_collapse_and_invalid_resolution() {
        for (r, n) in [(1., 3), (2., 3), (0., 2), (0.1, 0), (0.1, 9)] {
            assert!(rounded(r, n).is_err());
        }
    }
}
