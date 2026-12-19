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
convex envelopes of closed triangle meshes and sweeps. Cylinders have analytic
inertia, sensor rays, sphere contacts and fully supported box-face contacts.
Other contacts use an inscribed 48-sided prism (radial deficit at most
1 - cos(pi/48), or 0.214% of radius). Explicit legacy cylinder_proxy="box"
preserves the old approximation. For meshes, SciPy computes hull topology once
during compilation, Rust checks face consistency and applies separating-axis
tests, edge clipping and contact reduction. A hull may contain at most 512
vertices. Use small collision meshes for throughput. A single hull fills
concavities. Rust integrates mass and inertia from the original closed surface,
including off-center COMs. Free bodies support one part, with linear velocity
at COM, pose at the body origin and angular velocity in world axes.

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
