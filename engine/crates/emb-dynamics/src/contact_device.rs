// Per-world transfer format: [q, v, k, d, collider count, contact count,
// collider records, contact records, closure settings]. All offsets measured in f64 words.
// Validated by the CPU constructor. Prior contact slots seed persistent rigid contacts across launches.
pub const MAX_COLLIDERS: usize = 512;
pub const MAX_HITS: usize = 64;
pub const BODY_WORDS: usize = 47;
pub const HIT_WORDS: usize = 12;
const SETTINGS: usize = 12 + MAX_PINS * 23;
const FIXED: usize = 96 * 1024;
const PER_BODY: usize = 704 + core::mem::size_of::<RkBody>();
pub fn scratch_bytes(n: usize, stride: usize) -> Option<usize> {
    let words = stride.checked_sub(width(n, 0))?;
    let count = words / BODY_WORDS;
    if count > MAX_COLLIDERS || words % BODY_WORDS != 0 {
        return None;
    }
    Some(FIXED + count * PER_BODY)
}
#[cfg(target_arch = "nvptx64")]
const _: () = {
    use core::mem::size_of;
    assert!((size_of::<Contact>() + size_of::<Constraint>()) * MAX_HITS <= FIXED);
    assert!(
        size_of::<Body>()
            + size_of::<Mount>()
            + size_of::<Shape>()
            + size_of::<Proxy>()
            + size_of::<RkBody>()
            <= PER_BODY
    );
};
pub fn width(n: usize, bodies: usize) -> usize {
    2 * n + 4 + BODY_WORDS * bodies + HIT_WORDS * MAX_HITS + SETTINGS
}

#[cfg(not(target_arch = "nvptx64"))]
impl World {
    /// Import only dynamic coordinates and reactions. Never overwrite geometry,
    /// actuator limits or mass properties with device output.
    pub fn sync_device(&mut self, x: &[f64], steps: u64) -> Result<(), &'static str> {
        let n = self.state.q.len();
        let count = self.bodies.len();
        if x.len() != width(n, count)
            || !x.iter().all(|v| v.is_finite())
            || x[2 * n + 2] != count as f64
            || x[2 * n + 3].fract() != 0.
            || !(0.0..=MAX_HITS as f64).contains(&x[2 * n + 3])
        {
            return Err("invalid device state");
        }
        let tick = self.state.tick.checked_add(steps).ok_or("tick overflow")?;
        let (bodies, hits) = x[2 * n + 4..].split_at(count * BODY_WORDS);
        for (b, a) in self.bodies.iter().zip(bodies.chunks_exact(BODY_WORDS)) {
            if b.mass > 0. && (a[3..7].iter().map(|x| x * x).sum::<f64>() - 1.).abs() > 1e-8 {
                return Err("invalid device orientation");
            }
        }
        let mut contacts = Vec::new();
        for a in hits.chunks_exact(HIT_WORDS).take(x[2 * n + 3] as usize) {
            let (i, j) = (a[0] as usize, a[1] as usize);
            if a[0] != i as f64
                || a[1] != j as f64
                || i >= self.part_count()
                || j >= self.part_count()
            {
                return Err("invalid contact pair");
            }
            contacts.push(Contact {
                a: i,
                b: j,
                point: triple(a, 2),
                normal: triple(a, 5),
                depth: a[8],
                impulse: triple(a, 9),
            })
        }
        self.state.tick = tick;
        self.state.q.copy_from_slice(&x[..n]);
        self.state.v.copy_from_slice(&x[n..2 * n]);
        for (b, a) in self.bodies.iter_mut().zip(bodies.chunks_exact(BODY_WORDS)) {
            if b.mass > 0. {
                b.p = triple(a, 0);
                b.quat = quat(a, 3);
                b.v = triple(a, 7);
                b.w = triple(a, 10);
            }
        }
        self.contacts = contacts;
        Ok(())
    }
    pub fn device_geometry(&self) -> Vec<u64> {
        let mut geo = crate::convex::pack(&self.bodies);
        if geo.is_empty() {
            geo.push(0);
        }
        if self.model.tendons.is_empty() && self.model.sections.is_empty() {
            return geo;
        }
        let mut out = vec![
            u64::MAX,
            self.model.tendons.len() as u64,
            self.model.sections.len() as u64,
        ];
        out.extend(self.model.sections.iter().map(|x| x.to_bits()));
        out.extend(self.model.tendons.iter().map(|x| x.to_bits()));
        out.extend(geo);
        out
    }
    pub fn device_record(&self) -> Result<(&Model, Vec<f64>), &'static str> {
        if self.bodies.len() > MAX_COLLIDERS {
            return Err("CUDA contacts require at most 512 colliders");
        }
        if self.contacts.len() > MAX_HITS {
            return Err("too many initial contacts");
        }
        let mut x = self.state.q.clone();
        x.extend(&self.state.v);
        // Negative time selects relaxation. Negative ratio selects its pyramid variant.
        x.extend(match self.compliance {
            Response::Rigid => [0.; 2],
            Response::Spring(kd) => kd,
            Response::Relaxation(t, r) => [-t, r],
            Response::Pyramid(t, r) => [-t, -r],
            Response::Elliptic(t, r) => [t, -r],
        });
        x.extend([self.bodies.len() as f64, self.contacts.len() as f64]);
        for (b, m) in self.bodies.iter().zip(self.mounts.iter()) {
            x.extend(b.p);
            x.extend(b.quat);
            x.extend(b.v);
            x.extend(b.w);
            x.extend(b.half);
            x.extend([
                b.mass,
                b.friction,
                b.link.map_or(-1., |k| k as f64),
                b.sphere as u8 as f64,
                b.inertial.is_some() as u8 as f64,
            ]);
            let (c, t) = b.inertial.unwrap_or_default();
            x.extend(c);
            x.extend(t.into_iter().flatten());
            x.extend([
                m.owner as f64,
                m.part as f64,
                m.exclude_link.map_or(-1., |k| k as f64),
            ]);
            x.extend(m.offset);
            x.extend(m.quat);
            x.extend([
                m.contype as f64,
                m.conaffinity as f64,
                m.exclusion_mask as f64,
                m.normal_only as u8 as f64,
            ]);
        }
        assert_eq!(
            x.len() + MAX_HITS * HIT_WORDS + SETTINGS,
            width(self.state.q.len(), self.bodies.len())
        );
        for c in &self.contacts {
            x.extend([c.a as f64, c.b as f64]);
            x.extend(c.point);
            x.extend(c.normal);
            x.push(c.depth);
            x.extend(c.impulse)
        }
        let end = width(self.state.q.len(), self.bodies.len());
        x.resize(end - SETTINGS, 0.);
        x.extend([self.max_friction as u8 as f64, self.pins.len() as f64]);
        x.push(self.impratio);
        x.push((self.euler as u8 | ((self.model.integrator as u8) << 1)) as f64);
        x.extend(self.model.gravity);
        x.extend([self.model.fluid.density, self.model.fluid.viscosity]);
        x.extend(self.model.fluid.wind);
        for e in self.pins.iter() {
            let p = e.pin;
            x.extend([p.a as f64, p.b.map_or(-1., |i| i as f64)]);
            x.extend(p.local_a);
            x.extend(p.local_b);
            x.extend(match e.law {
                Law::Point => [0.; 6],
                Law::Rotation([w, a, b, c], scale) => [1., w, a, b, c, scale],
                Law::Joint([a, b, c, d, e]) => [2., a, b, c, d, e],
            });
            if let Some(s) = e.soft {
                x.push(1.);
                x.extend(s.solref);
                x.extend(s.solimp);
                x.push(s.weight);
            } else {
                x.extend([0.; 9])
            }
        }
        x.resize(end, 0.);
        Ok((&self.model, x))
    }
}

fn triple(a: &[f64], i: usize) -> V {
    [a[i], a[i + 1], a[i + 2]]
}
fn quat(a: &[f64], i: usize) -> [f64; 4] {
    [a[i], a[i + 1], a[i + 2], a[i + 3]]
}
#[cfg(target_arch = "nvptx64")]
fn simulate(
    ws: &mut Arena<'_>,
    geometry: *const u64,
    m: &Equations,
    x: &mut [f64],
    commands: &[f64],
    loads: &[Wrench],
    steps: u32,
) -> Result<(), &'static str> {
    let n = m.links.len();
    let count = x[2 * n + 2] as usize;
    if count > MAX_COLLIDERS || width(n, count) != x.len() {
        return Err("bad record");
    }
    let k = x[2 * n];
    let d = x[2 * n + 1];
    let compliance = if k < 0. && d < 0. {
        Response::Pyramid(-k, -d)
    } else if k < 0. {
        Response::Relaxation(-k, d)
    } else if k > 0. && d < 0. {
        Response::Elliptic(k, -d)
    } else if k > 0. {
        Response::Spring([k, d])
    } else {
        Response::Rigid
    };
    let nrk = if m.fluid.enabled()
        || matches!(m.integrator, Integrator::Rk4 | Integrator::Implicit)
        || matches!(compliance, Response::Elliptic(..) | Response::Pyramid(..))
    {
        count
    } else {
        0
    };
    let rk = &mut ws.take::<RkBody, MAX_COLLIDERS>(nrk)?;
    for _ in 0..nrk {
        rk.push(RkBody::default());
    }
    let bodies = &mut ws.take::<Body, MAX_COLLIDERS>(count)?;
    let mounts = &mut ws.take::<Mount, MAX_COLLIDERS>(count)?;
    let shapes = &mut ws.take::<Shape, MAX_COLLIDERS>(count)?;
    let proxies = &mut ws.take::<Proxy, MAX_COLLIDERS>(count)?;
    let contacts = &mut ws.take::<Contact, MAX_HITS>(MAX_HITS)?;
    let constraints = &mut ws.take::<Constraint, MAX_HITS>(MAX_HITS)?;
    for j in 0..count {
        let a = &x[2 * n + 4 + j * BODY_WORDS..];
        bodies.push(Body {
            hull: Some(unsafe { crate::convex::Hull::read(geometry, j) }),
            p: triple(a, 0),
            quat: quat(a, 3),
            v: triple(a, 7),
            w: triple(a, 10),
            half: triple(a, 13),
            mass: a[16],
            friction: a[17],
            link: (a[18] >= 0.).then_some(a[18] as usize),
            sphere: a[19] != 0.,
            inertial: (a[20] != 0.)
                .then_some((triple(a, 21), [triple(a, 24), triple(a, 27), triple(a, 30)])),
        });
        mounts.push(Mount {
            owner: a[33] as usize,
            part: a[34] as usize,
            exclude_link: (a[35] >= 0.).then_some(a[35] as usize),
            offset: triple(a, 36),
            quat: quat(a, 39),
            contype: a[43] as u32,
            conaffinity: a[44] as u32,
            exclusion_mask: a[45] as u32,
            normal_only: a[46] != 0.,
        });
    }
    let prior = x[2 * n + 3] as usize;
    if prior > MAX_HITS {
        return Err("invalid prior manifold");
    }
    for i in 0..prior {
        let row = &x[2 * n + 4 + count * BODY_WORDS + i * HIT_WORDS..];
        contacts.push(Contact {
            a: row[0] as usize,
            b: row[1] as usize,
            point: triple(row, 2),
            normal: triple(row, 5),
            depth: row[8],
            impulse: triple(row, 9),
        });
    }
    let extra = &x[x.len() - SETTINGS..];
    let max_friction = extra[0] != 0.;
    let num = extra[1] as usize;
    if num > MAX_PINS {
        return Err("invalid closures");
    }
    let impratio = extra[2];
    let euler = extra[3] as i64 & 1 != 0;
    let mut pins = [Equality::default(); MAX_PINS];
    for i in 0..num {
        let row = &extra[12 + 23 * i..];
        let a = row[0] as usize;
        let b = if row[1] < 0. {
            None
        } else {
            Some(row[1] as usize)
        };
        if a >= n + count || b.is_some_and(|k| k >= n + count) {
            return Err("bad pin index");
        }
        let law = match row[8] as u32 {
            0 => Law::Point,
            1 if row[13].is_finite() && row[13] >= 0. => Law::Rotation(quat(row, 9), row[13]),
            2 if a < n && b.map_or(true, |j| j < n) => {
                Law::Joint([row[9], row[10], row[11], row[12], row[13]])
            }
            _ => return Err("bad device equality"),
        };
        pins[i] = Equality {
            soft: if row[14] == 0. {
                None
            } else {
                let mut soft = Compliance::new(
                    [row[15], row[16]],
                    [row[17], row[18], row[19], row[20], row[21]],
                )?;
                if !row[22].is_finite() || row[22] < 0. {
                    return Err("invalid equality weight");
                }
                soft.weight = row[22];
                Some(soft)
            },
            law,
            pin: Pin {
                a,
                b,
                local_a: triple(row, 2),
                local_b: triple(row, 5),
            },
        };
    }
    let mut frames = [m.root(); GPU_LIMIT];
    let mut l = [0.; GPU_LIMIT * (GPU_LIMIT + 1) / 2];
    let mut b = [0.; GPU_LIMIT];
    let Some((q, v)) = x[..2 * n].split_at_mut_checked(n) else {
        return Err("bad joint stride");
    };
    for _ in 0..steps {
        m.step(
            q,
            v,
            &commands[..n],
            Some(&commands[n..]),
            &mut frames[..n],
            &mut l[..m.pattern.words],
            &mut b[..n],
            |stage, q, v, frames, l, b| {
                resolve(
                    m,
                    q,
                    v,
                    &commands[..n],
                    Some(&commands[n..]),
                    loads,
                    b,
                    frames,
                    l,
                    bodies,
                    mounts,
                    compliance,
                    &pins[..num],
                    max_friction,
                    impratio,
                    euler,
                    stage,
                    rk,
                    contacts,
                    proxies,
                    shapes,
                    constraints,
                )
            },
        )?;
    }
    x[2 * n + 3] = contacts.len() as f64;
    for (j, b) in bodies.iter().enumerate() {
        let a = &mut x[2 * n + 4 + j * BODY_WORDS..];
        a[..3].copy_from_slice(&b.p);
        a[3..7].copy_from_slice(&b.quat);
        a[7..10].copy_from_slice(&b.v);
        a[10..13].copy_from_slice(&b.w);
    }
    for (j, c) in contacts.iter().enumerate() {
        let a = &mut x[2 * n + 4 + count * BODY_WORDS + j * HIT_WORDS..];
        a[0] = c.a as f64;
        a[1] = c.b as f64;
        a[2..5].copy_from_slice(&c.point);
        a[5..8].copy_from_slice(&c.normal);
        a[8] = c.depth;
        a[9..12].copy_from_slice(&c.impulse);
    }
    Ok(())
}
#[cfg(target_arch = "nvptx64")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn advance_contact(
    models: *const DeviceLink,
    current: *const f64,
    candidate: *mut f64,
    commands: *const f64,
    count: u32,
    n: u32,
    steps: u32,
    dt: f64,
    stride: u32,
    scratch: *mut u8,
    geometry: *const u64,
    load_count: u32,
) {
    let tid: u32;
    let block: u32;
    let size: u32;
    asm!("mov.u32 {}, %tid.x;",out(reg32) tid);
    asm!("mov.u32 {}, %ctaid.x;",out(reg32) block);
    asm!("mov.u32 {}, %ntid.x;",out(reg32) size);
    let i = block * size + tid;
    if i >= count {
        return;
    }
    let n = n as usize;
    let base = i as usize * n;
    let models = models.add(base);
    let mut links = [Link::default(); GPU_LIMIT];
    for j in 0..n {
        links[j] = (*models.add(j)).decode()
    }

    let start = i as usize * stride as usize;
    let x = core::slice::from_raw_parts_mut(candidate.add(start), stride as usize);
    if !core::ptr::eq(current, candidate) {
        for j in 0..x.len() {
            x[j] = *current.add(start + j)
        }
    } else if !x[0].is_finite() {
        return;
    }
    // A finished or unobservable trial retains the last state, even when
    // other controllers need more ticks.
    if *commands.add(count as usize * 2 * n + i as usize) != 0. {
        return;
    }
    let geometry = geometry.add(*geometry.add(i as usize) as usize);
    let Some(bytes) = scratch_bytes(n, stride as usize) else {
        x[0] = f64::NAN;
        return;
    };
    // The immutable host-packed table starts with hull offsets or an
    // optional binary64 tendon block. Never take lengths from mutable state.
    let (sections, tendons, geometry) = if *geometry == u64::MAX {
        let words = *geometry.add(1) as usize;
        let nsec = *geometry.add(2) as usize;
        (
            core::slice::from_raw_parts(geometry.add(3).cast::<f64>(), nsec),
            core::slice::from_raw_parts(geometry.add(3 + nsec).cast::<f64>(), words),
            geometry.add(3 + nsec + words),
        )
    } else {
        (&[][..], &[][..], geometry)
    };
    let m = Equations {
        sections,
        fluid: Fluid {
            density: x[x.len() - SETTINGS + 7],
            viscosity: x[x.len() - SETTINGS + 8],
            wind: triple(x, x.len() - SETTINGS + 9),
        },
        tendons,
        integrator: Integrator::decode((x[x.len() - SETTINGS + 3] as i64) >> 1),
        pattern: &MassPattern::new(&links[..n]),
        links: &links[..n],
        gravity: triple(x, x.len() - SETTINGS + 4),
        dt,
    };
    // SAFETY: host and kernel derive the same aligned byte span from the
    // validated joint count and immutable stride, never from device state.
    let region = core::slice::from_raw_parts_mut(scratch.add(i as usize * bytes).cast(), bytes / 8);
    // Loads follow all target/effort pairs and inactive masks. No extra
    // transfer in the default case. Validate against immutable record width.
    let k = load_count as usize;
    if k != 0 && (k > MAX_COLLIDERS || width(n, k) != x.len()) {
        x[0] = f64::NAN;
        return;
    }
    let loads = if k == 0 {
        &[][..]
    } else {
        core::slice::from_raw_parts(
            commands
                .add(count as usize * (2 * n + 1) + i as usize * k * 6)
                .cast::<Wrench>(),
            k,
        )
    };
    if simulate(
        &mut Arena(region),
        geometry,
        &m,
        x,
        core::slice::from_raw_parts(commands.add(2 * base), 2 * n),
        loads,
        steps,
    )
    .is_err()
    {
        x[0] = f64::NAN
    }
}
