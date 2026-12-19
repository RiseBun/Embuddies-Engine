// Per-world transfer format: [q, v, k, d, collider count, contact count,
// collider records, contact records]. All offsets measured in f64 words.
// Validated by the CPU constructor. Contact slots are outputs, never inputs.
pub const SCRATCH_BYTES: usize = 80 * 1024;
#[cfg(target_arch = "nvptx64")]
struct Workspace {
    bodies: SceneList<Body>,
    mounts: SceneList<Mount>,
    contacts: SceneList<Contact>,
    shapes: SceneList<Shape>,
    constraints: SceneList<Constraint>,
}
#[cfg(target_arch = "nvptx64")]
const _: () = assert!(
    core::mem::size_of::<Workspace>() <= SCRATCH_BYTES && core::mem::align_of::<Workspace>() <= 8
);
pub const MAX_HITS: usize = 32;
pub const BODY_WORDS: usize = 43;
pub const HIT_WORDS: usize = 12;
pub fn width(n: usize, bodies: usize) -> usize {
    2 * n + 4 + BODY_WORDS * bodies + HIT_WORDS * MAX_HITS
}

#[cfg(not(target_arch = "nvptx64"))]
impl World {
    pub fn device_record(&self) -> Result<(&Model, Vec<f64>), &'static str> {
        if self.bodies.len() > 32 || self.bodies.iter().any(|b| b.hull.is_some()) {
            return Err("CUDA contacts require at most 32 sphere/box colliders; use CPU for hulls or cylinders");
        }
        if self.contacts.len() > MAX_HITS {
            return Err("too many initial contacts");
        }
        let mut x = self.state.q.clone();
        x.extend(&self.state.v);
        x.extend(self.compliance.unwrap_or([0.; 2]));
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
        }
        assert_eq!(
            x.len() + MAX_HITS * HIT_WORDS,
            width(self.state.q.len(), self.bodies.len())
        );
        for c in &self.contacts {
            x.extend([c.a as f64, c.b as f64]);
            x.extend(c.point);
            x.extend(c.normal);
            x.push(c.depth);
            x.extend(c.impulse)
        }
        x.resize(width(self.state.q.len(), self.bodies.len()), 0.);
        Ok((&self.model, x))
    }
}

#[cfg(target_arch = "nvptx64")]
fn triple(a: &[f64], i: usize) -> V {
    [a[i], a[i + 1], a[i + 2]]
}
#[cfg(target_arch = "nvptx64")]
fn quat(a: &[f64], i: usize) -> [f64; 4] {
    [a[i], a[i + 1], a[i + 2], a[i + 3]]
}
#[cfg(target_arch = "nvptx64")]
fn simulate(
    ws: &mut Workspace,
    m: &Equations,
    x: &mut [f64],
    commands: &[f64],
    steps: u32,
) -> Result<(), &'static str> {
    let n = m.links.len();
    let count = x[2 * n + 2] as usize;
    if count > 32 || width(n, count) != x.len() {
        return Err("bad record");
    }
    let k = x[2 * n];
    let d = x[2 * n + 1];
    let compliance = (k != 0. || d != 0.).then_some([k, d]);
    let Workspace {
        bodies,
        mounts,
        contacts,
        shapes,
        constraints,
    } = ws;
    bodies.clear();
    mounts.clear();
    contacts.clear();
    for j in 0..count {
        let a = &x[2 * n + 4 + j * BODY_WORDS..];
        bodies.push(Body {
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
        });
    }
    let mut frames = [m.root(); GPU_LIMIT];
    let mut l = [0.; GPU_LIMIT * GPU_LIMIT];
    let mut b = [0.; GPU_LIMIT];
    let (q, v) = x[..2 * n].split_at_mut(n);
    for _ in 0..steps {
        m.velocity(
            q,
            v,
            &commands[..n],
            Some(&commands[n..]),
            &mut frames[..n],
            &mut l[..n * n],
            &mut b[..n],
        )?;
        resolve(
            m,
            &frames[..n],
            &l[..n * n],
            v,
            bodies,
            mounts,
            compliance,
            contacts,
            shapes,
            constraints,
        )?;
        m.position(q, v)?;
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
    let m = Equations {
        links: &links[..n],
        gravity: [0., 0., -9.81],
        dt,
    };
    let start = i as usize * stride as usize;
    let x = core::slice::from_raw_parts_mut(candidate.add(start), stride as usize);
    if !core::ptr::eq(current, candidate) {
        for j in 0..x.len() {
            x[j] = *current.add(start + j)
        }
    } else if !x[0].is_finite() {
        return;
    }
    // Each world has a distinct aligned region. Initialize the length fields
    // before borrowing. All remaining fields are MaybeUninit arrays.
    let ptr = scratch.add(i as usize * SCRATCH_BYTES).cast::<Workspace>();
    core::ptr::addr_of_mut!((*ptr).bodies.len).write(0);
    core::ptr::addr_of_mut!((*ptr).mounts.len).write(0);
    core::ptr::addr_of_mut!((*ptr).contacts.len).write(0);
    core::ptr::addr_of_mut!((*ptr).shapes.len).write(0);
    core::ptr::addr_of_mut!((*ptr).constraints.len).write(0);
    if simulate(
        &mut *ptr,
        &m,
        x,
        core::slice::from_raw_parts(commands.add(2 * base), 2 * n),
        steps,
    )
    .is_err()
    {
        x[0] = f64::NAN
    }
}
