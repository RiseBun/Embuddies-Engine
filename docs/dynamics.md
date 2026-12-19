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
Spheres and oriented boxes support fixed, driven and free motion. Free bodies
require one centered primitive. Driven parts use the same compound inertia as
the isolated solver. Studio's contact training makes a separate job-local JSON
with `cylinder_proxy: "box"` for bounding-box contacts, preserving cylinder mass
and inertia. Other unsupported shapes fail. Use `--contacts` for native PPO/BC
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
