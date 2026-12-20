// Four nonnegative edge impulses. Work in contact coordinates so the
// articulated velocity update is applied only once per block sweep.
#[derive(Default, Clone, Copy)]
struct Pyramid {
    edges: [f64; 4],
    target: V,
    previous: [f64; 4],
    delta: V,
    step: f64,
}
fn inverse_weight(m: &Equations, f: &[Frame], l: &[f64], b: &Body) -> f64 {
    if b.mass > 0. {
        return 1. / b.mass;
    }
    let Some(id) = b.link else {
        return 0.;
    };
    let center = add(f[id].p, rotate(f[id].r, m.links[id].com));
    let mut weight = 0.;
    for dir in ID {
        let mut j = vec![0.; f.len()];
        let mut idx = Some(id);
        while let Some(k) = idx {
            let link = &m.links[k];
            let axis = f[k].axis;
            j[link.coupled.unwrap_or(k)] += dot(
                dir,
                if link.slide {
                    axis
                } else {
                    cross(axis, sub(center, f[k].p))
                },
            );
            idx = link.parent;
        }
        let dv = backsolve(m, l, j.clone());
        weight += dv.iter().zip(j.iter()).map(|(a, b)| a * b).sum::<f64>();
    }
    weight / 3.
}

fn prepare_edges(rows: &mut [Constraint]) {
    // The trace bounds the largest eigenvalue of the positive semidefinite
    // edge-space mass operator. Do not couple independent islands.
    let mut bound = [0.; MAX_COLLIDERS];
    for c in rows.iter() {
        bound[c.island] +=
            4. * c.rows[0].den + 2. * c.mu * c.mu * (c.rows[1].den + c.rows[2].den) + c.softness;
    }
    for c in rows.iter_mut() {
        c.pyramid.step = 1. / bound[c.island];
    }
}
fn solve_edges(
    c: &mut Constraint,
    bodies: &[Body],
    pair: [usize; 2],
    v: &[f64],
    momentum: f64,
) -> f64 {
    let mut speed = c.pyramid.target;
    for k in 0..3 {
        speed[k] -= c.rows[k].speed(bodies, pair, v);
    }
    project_edges(
        &mut c.pyramid,
        &mut c.lambda,
        c.mu,
        c.softness,
        speed,
        momentum,
    )
}
#[inline(always)]
fn project_edges(
    p: &mut Pyramid,
    impulse: &mut V,
    friction: f64,
    softness: f64,
    speed: V,
    momentum: f64,
) -> f64 {
    let mut change = 0f64;
    let old = *impulse;
    let mut lambda = [0.; 3];
    for edge in 0..4 {
        let t = 1 + edge / 2;
        let mu = if edge % 2 == 0 { friction } else { -friction };
        let prev = p.edges[edge];
        let next = (prev + p.step * (speed[0] + mu * speed[t] - softness * prev)).max(0.);
        let delta = next - p.previous[edge];
        let extrapolated = if delta.abs() < 1e-12 {
            next
        } else {
            next + momentum * delta
        };
        p.previous[edge] = next;
        p.edges[edge] = extrapolated;
        change = change.max(delta.abs()).max((prev - next).abs());
        lambda[0] += extrapolated;
        lambda[t] += mu * extrapolated;
    }
    p.delta = sub(lambda, old);
    *impulse = lambda;
    change
}
