//! Organized metric XYZ (little endian f32) -> visible surface, never a solid collider.
use std::io::{self, Read, Write};

fn mesh(points: &[[f32; 3]], width: usize, limit: f32, mut out: impl Write) -> io::Result<usize> {
    let mut ids = vec![0; points.len()];
    let mut vertices = 0;
    for (i, &[x, y, z]) in points.iter().enumerate() {
        if z > 0. && [x, y, z].iter().all(|v| v.is_finite()) {
            vertices += 1;
            ids[i] = vertices;
            writeln!(out, "v {x:.6} {y:.6} {z:.6}")?;
        }
    }
    let near = |a: usize, b: usize| {
        (0..3)
            .map(|k| (points[a][k] - points[b][k]).powi(2))
            .sum::<f32>()
            <= limit * limit
    };
    let mut faces = 0;
    for y in 1..points.len() / width {
        for x in 1..width {
            let d = y * width + x;
            let (a, b, c) = (d - width - 1, d - width, d - 1);
            for [i, j, k] in [[a, c, b], [b, c, d]] {
                if ids[i] != 0
                    && ids[j] != 0
                    && ids[k] != 0
                    && near(i, j)
                    && near(j, k)
                    && near(i, k)
                {
                    writeln!(out, "f {} {} {}", ids[i], ids[j], ids[k])?;
                    faces += 1;
                }
            }
        }
    }
    out.flush()?;
    Ok(faces)
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let invalid = || io::Error::from(io::ErrorKind::InvalidInput);
    if args.len() != 4 {
        return Err(invalid());
    }
    let w: usize = args[1].parse().map_err(|_| invalid())?;
    let h: usize = args[2].parse().map_err(|_| invalid())?;
    let limit: f32 = args[3].parse().map_err(|_| invalid())?;
    if w < 2 || h < 2 || w.saturating_mul(h) > 2_000_000 || !(0. < limit && limit <= 1.) {
        return Err(invalid());
    }
    let mut raw = Vec::new();
    io::stdin()
        .take((w * h * 12 + 1) as u64)
        .read_to_end(&mut raw)?;
    if raw.len() != w * h * 12 {
        return Err(invalid());
    }
    let points: Vec<[f32; 3]> = raw
        .chunks_exact(12)
        .map(|p| {
            std::array::from_fn(|i| f32::from_le_bytes(p[i * 4..i * 4 + 4].try_into().unwrap()))
        })
        .collect();
    if mesh(&points, w, limit, io::BufWriter::new(io::stdout().lock()))? == 0 {
        return Err(invalid());
    }
    Ok(())
}

#[test]
fn avoids_holes_and_jumps() {
    let mut pts = [
        [0., 0., 1.],
        [0.01, 0., 1.],
        [0., 0.01, 1.],
        [0.01, 0.01, 1.],
    ];
    for (z, n) in [(1., 2), (0., 1), (2., 1), (f32::NAN, 1)] {
        pts[3][2] = z;
        assert_eq!(mesh(&pts, 2, 0.02, io::sink()).unwrap(), n);
    }
}
