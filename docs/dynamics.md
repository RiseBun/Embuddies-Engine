# Independent articulated dynamics

`emb-dynamics` is a Rust-only library, with no build script, FFI or third-party
dependencies. Run `cargo test --locked -p emb-dynamics` without any simulator
installation. The default Python build omits MuJoCo. The reference build uses 3.3.1 headers. See [native.md](native.md). Reference Studio rendering and legacy Panda tasks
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

## Native arms and the Panda benchmark

Set EMB_PANDA_XML to a trusted local Menagerie panda.xml with its adjacent assets.
Only the import step reads those files. The standalone wheel works without MuJoCo.
Run these from outside the source tree after installing the studio dependencies.

```sh
python -m embuddies.arm_import "$EMB_PANDA_XML" arm.json
python /path/to/scripts/verify_native_arm.py
# In the separate reference environment
python -m embuddies.arm_audit "$EMB_PANDA_XML"
```

The importer targets the Panda MJCF dialect. It reads radian, fixed-base trees
with explicit link inertias, origin joints, affine PD motors, boxes and convex
collision meshes. It welds fixed children, uses collision geometry for display
and drops cosmetic meshes. It is not a general MJCF converter. Do not use
untrusted XML. Imported inertia stays fixed during geometry edits. Recompute
it explicitly if editing mass distribution. No Menagerie assets are bundled.

The Rust solver accepts joint.home, kd, positive symmetric effort limits and
coupled (an earlier body ID, identical limits, type and home). It projects
the inertia, forces and contact Jacobians to unit-ratio shared coordinates.
Panda uses nine joint positions in radians/metres. The ninth target follows
the eighth. This hard equality differs from the reference soft tendon.
For dynamics queries use embuddies.dynamics.Dynamics(scene).evaluate(link,
q, v, acc, point). The query returns a world pose, 6 by n geometric Jacobian
at the link-local point and M(q) acc + bias before contacts, passive damping
or joint coupling. The audit compares these quantities at 32 seeded postures
and compares a 500-step contact-free trajectory separately.

The Studio benchmark starts with a block on a post between open fingers.
Gravity compensation and differential IK command the arm. Success requires
over 70 mm lift and nonzero bilateral finger impulses without support for
five consecutive recorded samples. No attachment constraints are used.
This tests retention, not perception, reaching, real hardware or contact parity.

## Depth-driven tabletop picks

With the same EMB_PANDA_XML, run the native wheel and reference environment separately.

```sh
python -m embuddies.pick_audit pick.json --workers 4 --seed 5241
python /path/to/scripts/verify_native_pick.py
# Reference build with MuJoCo
python /path/to/scripts/compare_tabletop.py paired.json --seed 5241
```

In Python, use embuddies.tabletop.tabletop(xml, xy, kind, size, density)
and batch(scenes, workers). Each Rust worker operates on its own world copy.
The calibrated virtual depth camera samples at reset. pick::locate unprojects
optical depth above a known support within a rectangular ROI and estimates
a trimmed bounding box for one isolated object. It consumes no mask, RGB,
payload pose or object class. Occlusions, multiple objects, moving targets and
unknown support surfaces require a different estimator.

Pick::command tracks a fixed orientation using damped least squares, joint limits,
quintic Cartesian interpolation and gravity compensation. Commands update every
10 ticks using joint positions and the magnitude of the net force on each finger
at the last physics substep. Ground truth and contact partners are reserved for
scoring. The target lift is 100 mm. Success requires completion and the same
70 mm, five-sample bilateral hold criterion as the pinch demo. No attachment,
force retuning or retries. A miss can indicate a tracking or grip timeout.
A lost grip indicates sustained force loss. The native audit compares complete
serial and parallel traces, with setup and sensing included in both timings.

The 24 light trials use 300 kg/m³ and the 6 stress trials 8000 kg/m³, with
independently sampled locations and dimensions (32–56 mm). They are separate
populations, not matched pairs for causal estimation. The reference script
replays identical native controls, including any early stop, and scores its
final five samples. Success agreement does not imply identical contact forces.
HDF5 stores the initial input depth separately from post-action camera frames.

## Effort control and matched grip trials

Use world.step(position_targets, effort=feedforward) on a native world. Each array
has one entry per joint, including followers. Position targets are coupled, but
feedforward applies to each coordinate separately before constraint projection.
Rust adds the input to PD drive output before the effort limit. Units are N on
slides and Nm on hinges. Omission preserves legacy commands. record(...,
efforts=sequence) stores the per-step input beside action, held over each stride.
Only add effort when replaying files containing that dataset.

For embuddies.tabletop.batch use mode="position" (default for legacy studies),
"constant" or "adaptive". Both augmented modes use tactile wrist centering
during closure and a closing force slew limit of 90 N/s per finger. The constant
mode ramps to 12 N additional closing effort after bilateral contact. Adaptive
uses axial reaction and shear to raise a bounded preload with a 0.40 target
shear/normal ratio and compensates vertical load via the tool Jacobian.
This is a friction margin heuristic, not a direct measurement of slip. The
effort bound is not a bound on total contact force. The controller receives
world-frame pad reactions, not density or object state. Mode differences include
wrist compensation, so success gains do not isolate a single causal factor.

Run scripts/grip_audit.py report.json --seed 9317 --density 8000 with
EMB_PANDA_XML set. Add --reference in the MuJoCo environment for open-loop
replay and closed-loop control driven by reference contacts and encoders.
The same depth target is used in all modes. The reference adds generalized
forces through qfrc_applied outside the XML actuator clamp. This is an
augmented simulation, not validation of stock actuator authority or hardware.
Scores require a bilateral hold and at least 70 mm lift over the final five
samples. The study does not test object damage or real grasp safety.

For parallel counterfactuals pass efforts shaped [branch, step, joint] to branches.rollout(paths, steps, efforts=efforts). Each branch starts from the same snapshot. Invalid requests leave the live world unchanged.

## Persistent contact manifolds

The CPU and CUDA solvers use the same projected Coulomb disk iteration.
A positive-definite 2x2 tangent effective inverse mass uses twice the
reciprocal trace to minimize the worst linear error factor. Rank-deficient
blocks use the reciprocal of the largest eigenvalue when nonzero.
Both rules include joint coupling and both
free-body angular terms. The disk projection then commutes with changes of
orthonormal tangent basis, even when the two principal masses differ.

Passive rigid contacts reuse a prior world-space impulse only once, for the same
ordered part pair and a nearby point with a similar normal. The lookup
radius is min(0.5 m/s times dt, 2 mm). Reject normal speeds above 0.15 m/s,
bias above 0.1 m/s or cached normal velocity increments above 0.5 m/s.
Project the impulse into the new friction cone before applying it. Impact
rejection is heuristic. Driven contacts start cold because actuator targets
can change while the poses stay fixed. Compliance and relaxation also
start from zero.

Free/free contact chains propagate load slowly. The solver allows up to
96 sweeps for connected constraints. Each dynamic island has its own
convergence mask so unrelated collisions cannot delay early exit. Other
constraints retain the 24-sweep cap. Sharing a static floor does not
connect islands. An articulation is treated as one coupled node.
Cloned worlds, restored frames and separate CUDA launches preserve contact
history. When manually teleporting by mutating public Rust state, clear
`world.contacts` too. Use `World::replay` for explicit pose changes.

Run `python scripts/verify_stack.py stack.json` with the CUDA build and
MuJoCo 3.3.1. The audit checks rotated slides, two to eight stacked boxes,
snapshot replay and CPU/CUDA agreement over one second. It samples every
20 ms. The reference uses elliptic friction and default soft contacts;
height and jitter are descriptive, not a requirement that rigid bodies
compress like the reference. Use `--cpu` to omit the GPU or `--baseline`
to record a pre-change build without the new thresholds.

Additional contact checks (CPU baseline and candidate in separate environments):

```sh
python scripts/verify_tower.py tower.json
python scripts/verify_rotation.py current.json
# Generate old.json with the same verify_rotation.py using --baseline and the prior wheel.
python scripts/compare_sliding.py old.json current.json slip.json
```

The tower test records the top body every 100 ms over ten simulated seconds.
The rotation test compares 32 setups with and without a global yaw. Sliding
error uses the horizontal endpoint at 700 ms against each corresponding
MuJoCo pose. All tests are synthetic and do not identify real materials.

During force-controlled closure a reversal of unilateral pad loading halves
the next lateral correction (up to six halvings). This limits chatter without
relaxing the bilateral dwell or timeout. Run the fixed Panda pressure suite
with `python scripts/grip_audit.py pressure.json --require-force-success --reference`
and EMB_PANDA_XML set. The gate covers both native force modes on this fixture.
Reference feedback and action replay are reported separately.

### High-speed passive contacts

The rigid CPU and CUDA paths share a translational sweep for spheres and
oriented boxes. The initial contact solve and gravity kick run once. A movable
primitive travelling at least half its smallest half-extent tests relative
motion over the remaining tick against passive primitives, including thin
static obstacles. Both absolute and relative travel must clear that threshold.
Swept bounds prune pairs before a 15-axis interval test or a piecewise quadratic
distance test against the rounded box. The search costs O(fast shapes × shapes).
The earliest new impact splits drift, then the usual manifold solver handles
passive contacts, including simultaneous hits. Remaining time uses the new
velocities. A tick can split at up to 16 impact times. Exceeding this limit
fails the step. Reduce dt if the event or GPU contact budget is exhausted.

A contact list can contain multiple impulses for a part pair during one tick.
Sum them for total impulse. Reported force is impulse divided by the full
physics dt, not peak impact force. Only the final tick is returned by a
multi-tick call.

The sweep assumes fixed orientation during prediction. Rotation is integrated
during drift. Fast spinning bodies, offset compound parts, moving joint links,
general convex hulls, contacts already overlapping at tick start and compliant
response still require small timesteps. Near-grazing collisions below numerical
resolution can be missed. This is not a general continuous solver for robot links.

Run `python scripts/verify_impact.py impacts.json` against an installed native
wheel. Use `--cpu-only` without CUDA. The analytic benchmark includes eight
world replicas, snapshot replay, a 1 mm barrier, near misses, varying orientations,
speeds and broadphase sizes. Use `--baseline` only to measure older versions.
