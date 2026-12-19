# Independent articulated dynamics

`emb-dynamics` is a Rust-only library, with no build script, FFI or third-party
dependencies. Run `cargo test --locked -p emb-dynamics` without any simulator
installation. The default Python build omits MuJoCo. The reference build uses 3.3.1 headers. See [native.md](native.md). Reference Studio rendering and Panda tasks
continue to require MuJoCo. Blender is a separate authoring bridge.

## Position tracking

```sh
python -m embuddies train runs/native --independent --worlds 32 --updates 10 --mode ppo
python -m embuddies train runs/bc --independent --worlds 8 --updates 5 --mode bc
python -m unittest discover -s tests -p test_dynamics.py
```

The independent path reads Engine JSON (including for --train and the legacy
--test-xml argument). Python computes composite mass properties for boxes,
cylinders and spheres. Rust integrates each fixed-base joint tree in SI units
using recursive acceleration bias, projected spatial inertia, dense Cholesky,
implicit joint damping and semi-implicit Euler. Each control interval commits
all worlds or none. The Python GIL is released during integration. Parallelism
is CPU-based even when training the policy on CUDA.

Use Studio's isolated joint option only for tracking. Loose props, collisions,
friction and contact forces are excluded. Joint stops use inelastic coordinate
clamping, not a coupled constraint solver. The regression disables contacts
on the reference model and stays clear of stops. Use the MuJoCo backend for
contact evaluation and Panda manipulation. No fallback occurs on unsupported
link shapes. The native ABI accepts one hinge or slide per moving body, at
most 64 ordered links and 256 worlds. Save Model + State together for replay.

## Coupled rigid contacts

Use `from embuddies.contact import ContactWorld` with Engine JSON.
```python
world = ContactWorld(scene, count=8, workers=4)
start = world.snapshot()
frames = world.step([[0.0] * len(world.joints) for _ in range(8)], steps=50)
print(frames[0]["bodies"], frames[0]["contacts"])
world.restore(start)
```

Supply a static support explicitly. No implicit infinite plane. Body rotations
use normalized wxyz, dimensions use metres, angular velocity is world-frame.
Supported collision geometry includes oriented boxes, spheres, cylinders and
convex partitions of closed triangle meshes and sweeps. Cylinders have analytic
inertia, sensor rays, sphere contacts and fully supported box-face contacts.
Other contacts use an inscribed 48-sided prism (radial deficit at most
1 - cos(pi/48), or 0.214% of radius). Explicit legacy cylinder_proxy="box"
preserves the old approximation. Rust partitions a closed, consistently wound, non-self-intersecting
polyhedron along face planes, classifies cells by solid angle, then checks
aggregate volume against the input within 1e-7 relative tolerance. The
compiler rejects meshes above 4096 vertices or 8192 triangles, 1020 support
planes, 128 cutting planes, 1024 intermediate or 128 retained cells, or
512 vertices per cell. Simplify detailed assets or author compound parts.
Explicit collision_proxies entries mapping a part ID to "convex_hull"
retain the SciPy legacy envelope and fill cavities. Cell seams can create
multiple simultaneous contact points, especially under compliant contact.

Free bodies share one pose and one inertia across all their parts. Rust
integrates each mesh over the original surface. Compound mass is additive,
so overlapping authored parts double-count their intersection. Linear
velocity is at COM, pose at the body origin and angular velocity in world
axes. Contacts and sensor IDs refer to authored parts, never cell indices.
See tests/test_native_compound.py for a swept channel and moving assembly.

By default each normal is a unilateral rigid impulse. To request a compliant
law set contact_response to {"stiffness":10000,"damping":100} in scene JSON.
These illustrative coefficients apply to each contact point in N/m and N s/m.
They are not calibrated material properties. The normal solver uses implicit
spring-damper feedback and accumulated impulses. Run
`python -m embuddies.geometry_audit results.json` in a reference installation
to compare 4 diagnostic and 16 additional drop orientations. The MuJoCo
comparison uses its own default contact parameters, not the native law.
Agreement on terminal pose does not imply force or trajectory equivalence.

Use `--contacts` for native PPO/BC
tracking, with one training JSON and one evaluation JSON. The default CLI
example is a joint tracking task, not a grasp policy. Studio policy replay uses the selected runtime.

Per tick the solver computes contacts before drifting poses, skips same-body
and direct parent/child link pairs, and projects impulses through the joint
mass factorization. Contact reports cover the final substep. Impulse on B is
in N·s and force is the equivalent mean over that substep. Friction uses the
geometric mean of the two coefficients and a circular Coulomb limit.
The solver uses discrete collision checks with no restitution or continuous
collision detection. Keep displacement small relative to the thinnest feature.
Contact stabilization, finite solver iterations and joint clamping can cause
drift. Do not assume numerical parity with MuJoCo in contact.
Run `cargo test -p emb-dynamics --test contact` and
`python -m unittest discover -s tests -p test_contact.py` for independent
and reference checks, including grip/release and zero-friction controls.
