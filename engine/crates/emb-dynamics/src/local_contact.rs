// Gather the rows used by the iterative solve in contiguous lane-local
// storage. The global scene arena remains the source of truth between ticks.
const CACHE_HITS: usize = 16;

#[derive(Clone, Copy)]
struct LocalRow<const N: usize, const S: usize> {
    jac: [f64; N],
    response: [f64; N],
    arm: [V; S],
    angular: [V; S],
    dir: V,
}
#[derive(Clone, Copy)]
struct LocalHit<const N: usize, const S: usize> {
    rows: [LocalRow<N, S>; 3],
    p: Pyramid,
    lambda: V,
    mu: f64,
    softness: f64,
    signed_mass: [f64; S],
    owner: [usize; S],
    bit: u32,
}

// No writes to simulation state until every row fits. Larger systems and
// active stops use the unrestricted solver, never truncated rows.
#[inline(never)]
fn local_sweeps<const N: usize, const B: usize, const S: usize>(
    rows: &mut [Constraint],
    mounts: &[Mount],
    bodies: &mut [Body],
    v: &mut [f64],
    rounds: usize,
) -> bool {
    use core::mem::MaybeUninit;
    if rows.is_empty() || rows.len() > CACHE_HITS || v.len() > N {
        return false;
    }
    let mut ids = [usize::MAX; B];
    let mut islands = [usize::MAX; CACHE_HITS];
    let mut used = 0;
    let mut cache = [MaybeUninit::<LocalHit<N, S>>::uninit(); CACHE_HITS];
    for (i, c) in rows.iter().enumerate() {
        let mut signed_mass = [0.; S];
        let mut owner = [0; S];
        let mut side = [0; S];
        let mut sides = 0;
        for (s, index) in [c.hit.a, c.hit.b].into_iter().enumerate() {
            let k = mounts[index].owner;
            if bodies[k].mass > 0. {
                if sides == S {
                    return false;
                }
                let mut slot = 0;
                while slot < used && ids[slot] != k {
                    slot += 1;
                }
                if slot == B {
                    return false;
                }
                if slot == used {
                    ids[used] = k;
                    used += 1;
                }
                owner[sides] = slot;
                side[sides] = s;
                signed_mass[sides] = if s == 0 {
                    -bodies[k].mass
                } else {
                    bodies[k].mass
                };
                sides += 1;
            }
        }
        let mut island = 0;
        while island < i && islands[island] != c.island {
            island += 1;
        }
        islands[i] = c.island;
        let packed = core::array::from_fn(|k| {
            let r = &c.rows[k];
            let mut jac = [0.; N];
            let mut response = [0.; N];
            for j in 0..v.len() {
                jac[j] = r.j[j];
                response[j] = r.delta[j];
            }
            LocalRow {
                jac,
                response,
                arm: side.map(|s| r.arms[s]),
                angular: side.map(|s| r.angular[s]),
                dir: r.dir,
            }
        });
        cache[i].write(LocalHit {
            rows: packed,
            p: c.pyramid,
            lambda: c.lambda,
            mu: c.mu,
            softness: c.softness,
            signed_mass,
            owner,
            bit: 1 << island,
        });
    }
    let mut vel = [0.; N];
    for i in 0..v.len() {
        vel[i] = v[i];
    }
    let mut lin = [[0.; 3]; B];
    let mut rot = lin;
    for i in 0..used {
        lin[i] = bodies[ids[i]].v;
        rot[i] = bodies[ids[i]].w;
    }
    let mut active = u32::MAX;
    for sweep in 0..rounds {
        let momentum = if sweep + 1 == rounds {
            0.
        } else {
            sweep as f64 / (sweep + 3) as f64
        };
        let mut changed = 0;
        // Read only the previous sweep. Accumulate in a separate velocity
        // bank in exactly the same order as the generic impulse pass.
        let mut out = vel;
        let mut u = lin;
        let mut w = rot;
        for cell in &mut cache[..rows.len()] {
            // SAFETY: every slot in this prefix was initialized above.
            let hit = unsafe { cell.assume_init_mut() };
            if active & hit.bit == 0 {
                continue;
            }
            let mut speed = hit.p.target;
            for k in 0..3 {
                let r = &hit.rows[k];
                let mut x = 0.;
                for j in 0..N {
                    x += r.jac[j] * vel[j];
                }
                for s in 0..S {
                    if hit.signed_mass[s] != 0. {
                        let a = hit.owner[s];
                        let sign = if hit.signed_mass[s] < 0. { -1. } else { 1. };
                        x += dot(r.arm[s], rot[a]) + dot(r.dir, lin[a]) * sign;
                    }
                }
                speed[k] -= x;
            }
            if project_edges(
                &mut hit.p,
                &mut hit.lambda,
                hit.mu,
                hit.softness,
                speed,
                momentum,
            ) > 1e-12
            {
                changed |= hit.bit;
            }
            for k in 0..3 {
                let r = &hit.rows[k];
                let impulse = hit.p.delta[k];
                for j in 0..N {
                    out[j] += impulse * r.response[j];
                }
                for s in 0..S {
                    if hit.signed_mass[s] != 0. {
                        let a = hit.owner[s];
                        w[a] = add(w[a], mul(r.angular[s], impulse));
                        u[a] = add(u[a], mul(r.dir, impulse / hit.signed_mass[s]));
                    }
                }
            }
        }
        vel = out;
        lin = u;
        rot = w;
        if changed == 0 {
            break;
        }
        active = changed;
    }
    for (i, c) in rows.iter_mut().enumerate() {
        // SAFETY: same initialized prefix.
        c.lambda = unsafe { cache[i].assume_init_ref() }.lambda;
    }
    for i in 0..v.len() {
        v[i] = vel[i];
    }
    for i in 0..used {
        bodies[ids[i]].v = lin[i];
        bodies[ids[i]].w = rot[i];
    }
    true
}
fn cached_sweeps(
    rows: &mut [Constraint],
    mounts: &[Mount],
    bodies: &mut [Body],
    v: &mut [f64],
    rounds: usize,
) -> bool {
    local_sweeps::<4, 1, 1>(rows, mounts, bodies, v, rounds)
        || local_sweeps::<GPU_LIMIT, 8, 2>(rows, mounts, bodies, v, rounds)
}
