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
