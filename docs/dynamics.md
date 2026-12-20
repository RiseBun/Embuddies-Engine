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
using [composite rigid body and recursive Newton-Euler dynamics](native-migration.md), reverse LDL factorization,
implicit joint damping and semi-implicit Euler. Each control interval commits
all worlds or none. The Python GIL is released during integration. For CUDA batches use the device paths described in [cuda.md](cuda.md).

Use Studio's isolated joint option only for tracking. Loose props, collisions,
friction and contact forces are excluded. Joint stops exchange impulses between
coordinates as described below. The regression disables contacts
on the reference model and stays clear of stops. Use the MuJoCo backend for
contact evaluation and Panda manipulation. No fallback occurs on unsupported
link shapes. The native ABI accepts one hinge or slide per moving body, at
most 64 ordered links and 256 worlds. Save Model + State together for replay.

## Coupled joint stops

The Rust CPU and CUDA articulation and contact paths model inelastic joint
limits. Drift stops at the earliest bound, including a hit on the last
instant of a tick. The solver projects outward speed along the corresponding
column of the inverse effective mass matrix. This transfers momentum to other
coordinates. Pose changes refresh the factor without adding another motor or
gravity kick. The master of each unit-ratio mimic group owns its limit row.

At simultaneous stops, signed accumulated impulses allow a constraint to
release when another reaction changes direction. The contact solver iterates
these rows with the external manifold. A limit reaction acts internally and is
not an extra entry in the external contact list. The isolated solver budgets
129 drift intervals. Stop projection allows 256 sweeps. Ill-conditioned
systems may exhaust these budgets and reject a step. The effective matrix
includes the implicit damping terms used for the actuator step.

Both CPU and CUDA accept `world.step(targets, steps=1, efforts=efforts)` on
`ContactWorld`. Inputs are per world and per joint, ordered by `world.joints`.
Additional effort (N or Nm) is added before motor saturation. Omit it for pure
position control. An invalid effort batch leaves all world states unchanged.

From outside the checkout, run
`python "$SRC/scripts/verify_stops.py" stops.json --reference` against an
installed wheel. Omit `--reference` for standalone tests or use `--cpu-only`
without CUDA. The 240 tests use coaxial or oblique slide and hinge pairs,
vary mass or inertia, and include motion clear of stops. Separate support
checks exercise simultaneous contact. The optional MuJoCo 3.3.1 comparison
uses its generalized mass matrix to independently compute the ideal hard-stop
transfer ratio. For a separate compliant comparison, run
`python "$SRC/scripts/compare_stops.py" .` beside stops.json. It advances
MuJoCo over the same 2 ms with 200 fine steps. The 96 sliding impacts are
repeated with three response times. Differences reflect solver assumptions
and integration as well as contact stiffness.

Use `python "$SRC/scripts/stress_stops.py" reversal.json --count 1024` to
test alternating internal loads and deterministic replay over 512 steps.
The CPU processes at most 256 worlds per batch. The CUDA path uses one
batch. Values are compared every eight steps.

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
Contact stabilization, finite solver iterations and joint impacts can cause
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

### High-speed rigid contacts

The CPU and CUDA paths share collision detection and response. Each tick
applies gravity, servo and external efforts once. The solver casts shapes
using post-impulse relative speed, including each ancestor joint and the
master speed for coupled fingers. It advances rigid poses and joint coordinates
together to the earliest impact. At a new pose it rebuilds the kinematic
frames and effective mass factor without applying a second velocity kick.
A fast drift also splits at joint limits. One successful tick still advances
the clock by exactly one, regardless of the number of impact events.

Linear casts start at half the smallest half-extent of travel, for both the
moving shape and relative displacement over an outer tick. The swept bounds
search is O(fast shapes × shapes). Sphere and box pairs use interval tests
or a piecewise quadratic rounded-box test. Convex polyhedra use swept face
normals and edge cross products. Sphere versus convex solid uses up to 32
closest-feature projections. Cylinder versus polyhedron uses the prism
approximation. The manifold solver checks the actual pose before applying
any impulse, including simultaneous hits on a linked mechanism.

For fast rotation, discard pairs outside the swept bounds after removing
shared ancestor motion. For the remaining pairs, recompute the tangent prediction on smaller intervals
using instantaneous orbital and surface speeds. The target travel per
interval is one eighth of the smallest half-extent while angular travel
exceeds the activation threshold. This is a sampled approximation, not
exact rotational CCD. Grazing contacts, extreme aspect ratios, geometry
offset far from its origin, rapidly changing velocities and tiny features
can require a smaller dt. Spring and relaxation modes still use discrete
contacts. The rigid solver allows up to 16 predicted impacts and 273 total
drift iterations per tick. A budget failure rejects the step. Reduce dt
for this or the GPU contact buffer limit.

A contact list can contain multiple impulses for a part pair during one tick.
Sum them for total impulse. Reported force divides impulse by the full
physics dt. Only the final tick is returned by a multi-tick call.

Run the following against installed wheels from outside the checkout. Both
native checks accept `--cpu-only` without CUDA. Use `--baseline` only when
measuring historical versions. Both compare scripts use MuJoCo 3.3.1. The timing and hold scripts require CUDA.

```sh
python "$SRC/scripts/verify_impact.py" impact.json
python "$SRC/scripts/compare_impact.py" .
python "$SRC/scripts/verify_servo_impact.py" servo.json
python "$SRC/scripts/compare_servo_impact.py" .
python "$SRC/scripts/stress_servo_impact.py" extra.json
python "$SRC/scripts/bench_servo_impact.py" bench.json
python "$SRC/scripts/verify_servo_hold.py" hold.json
```

The servo benchmark uses eight world replicas, snapshot replay, a 1 mm
barrier, near misses, varied orientation, contact time and speed. It checks
the final coordinate against an analytic, perfectly inelastic stop for a
single unconstrained servo kick. The synthetic high speeds stress the
integrator and do not specify achievable hardware speeds.

## Joint limit response (native runtime)

Omit `joint.limit_response` for the default inelastic stop. In Studio, open
the joint limit panel, choose an independent hinge or slide and save a soft
response to allow temporary travel beyond its range. This edits all coupled
followers and creates a restorable revision. The equivalent scene edit is:

```python
joint["limit_response"] = {"time_constant": 0.02, "damping_ratio": 1.0}
```

Use finite values with time constant in seconds >= 2 * dt and ratio >= 0.5.
This is separate from contact_response. Do not use compliant stops as safety
bounds. A penetrated stop adds a unilateral regularized impulse at the next
tick, with impedance rising from 0.90 to 0.95 over 0.001 m or rad. The solver
uses the current inverse mass and pre-kick velocity. Splitting a drift for a
hard stop does not reapply compliance. Rebuild the CUDA kernel with the host
library when upgrading the link layout. Rust Link literals need the new field
(limit_response: None for the default).

Run scripts/verify_soft_limits.py DIR/soft.json then scripts/compare_soft_limits.py
DIR with MuJoCo installed for the second command only. The comparison starts
with matched velocities after an impulse and measures two constant-inertia
axes over 200 ticks of 10 microseconds without external collisions. It does
not establish parity for changing inertia, loaded arms or grasping.

## Four-direction friction (optional)

For compliant contacts with an anisotropic friction pyramid, set

```python
scene["contact_response"] = dict(cone="pyramid", time_constant=0.02, damping_ratio=1.0)
```

or call Rust `World::with_pyramid(0.02, 1.0)` on a contact world. Studio
exposes the same setting in its native contact panel. Omit the whole
contact_response field to keep the rigid circular cone. Omit just cone to
keep the existing relaxation law with circular tangential projection.

Both host and device use four nonnegative impulses along n ± mu t1 and
n ± mu t2. They share a simultaneous projected gradient update with
extrapolation, a conservative per-island trace bound and a final projection.
Coefficients combine by maximum, unlike the geometric mean in the circular
law. Rotation of the tangent frame changes the pyramid. Box pairs measure
compliance to the manifold mid-plane while observations keep full depth.
Inertia weights use current COM mobility. For unconstrained joints the
acceleration solve precedes implicit damping. With active stops the solver
uses the joint solver's damped mass for both sets of constraints.

This mode has a higher compute cost, finite iteration budget and discrete
collision detection. It does not guarantee fewer errors at incipient slip.
Use rigid mode for swept impact tests. Contact forces here cannot establish
hardware grip safety. Run scripts/compare_cuda_contacts.py DIR/sweep.json
in a reference install and scripts/compare_pyramid.py DIR/sweep.json in
the native install. The latter reads the baseline, checks CPU/GPU parity and
split-step snapshot replay, and saves all paired heights to DIR/pyramid.json.

### CUDA contact working set

The standalone Rust GPU solver packs iterative pyramid rows into private
per-thread storage once per substep. It reads velocities from the previous
sweep and accumulates the next sweep in row order. Contact islands still
converge separately. Only the final velocities and impulses are published.
Nothing persists across ticks or snapshots. The host uses the generic solver.

The small layout handles up to four joints and one contacting free body.
The larger layout supports the existing device joint limit (12) and up to
eight contacting free bodies. Both handle at most 16 contact points. Larger
manifolds, more free bodies or active joint limits take the existing general
path, preserving full constraints within the original device limits.
Controllers, convergence tolerance and iteration budget are unchanged.

Run scripts/verify_contact_cache.py OUT.json against an installed native
CUDA wheel. For timings, run scripts/bench_contact_cache.py OLD.json with
the preceding wheel and then scripts/bench_contact_cache.py NEW.json OLD.json
with the candidate on the same GPU. This reports medians for three runs of
160 steps each including observation readback and decoding, excluding setup,
reset and digest generation. It checks full decoded state hashes at three
checkpoints, not just terminal success. Use scripts/compare_pyramid.py for
the separate 700-step MuJoCo comparison.

## Compound mass properties

Run `emb mass BODY.json` with the standalone Rust executable. No Python
interpreter, Blender or MuJoCo installation is required. Input is a body
with a parts array or the array itself. For example:

```json
{"parts":[{"kind":"box","size":[0.24,0.08,0.04],"density":2700},
          {"kind":"cylinder","radius":0.02,"height":0.08,"pos":[0.08,0,0.06],"density":7850}]}
```

The result contains mass_kg, center_m and inertia_kg_m2. The symmetric
inertia tensor is expressed in body axes about the compound center.
The calculation uses analytic primitive dimensions and integrates closed
meshes, sweeps and constructive solids. Nominal density defaults to
600 kg/m³. Poses use wxyz quaternions. Separate parts add material even
if they overlap. For a homogeneous solid use one union recipe instead.
The CLI always evaluates geometry. At runtime an explicit inertial record
overrides geometry for both driven links and free bodies. The arm importer
rotates and welds measured inertia tensors with the Rust mass module.

Use scripts/compare_mass.py OUT.json with MuJoCo 3.3.1 for a deterministic
256-assembly comparison against reconstructed principal-axis tensors.

### Torque-free angular drift

Free bodies store world angular velocity and linear velocity at the center
of mass. Between impulses the CPU and CUDA solvers advance body angular
momentum with implicit midpoint, paired with a Cayley update of the
orientation. This second-order drift preserves rotational energy and
world angular momentum to solver tolerance in torque-free motion.
Translation advances the center, then recovers the offset body origin.
Neither impacts nor friction are expected to conserve kinetic energy.

Each drift attempts 1, 2, 4, ... up to 256 angular substeps without repeating
forces, gravity or contact impulses. Every substep requires a midpoint
residual below 1e-14 of initial momentum (up to roundoff), at most 16
iterations, and an angular increment no greater than 0.125 radians before
Cayley normalization. Failure rejects the step. Reduce dt for very fast or
highly anisotropic bodies. This does not replace swept collision detection.

Run scripts/compare_spin.py OUTPUT.json in a native environment with MuJoCo
3.3.1 installed for the independent RK4 reference only. Use --cpu-only if
CUDA is unavailable. --baseline records results from a previous wheel
without applying the new error bounds. The reference integrates at 50 us
with gravity disabled. The native free body falls under gravity. The
comparison checks orientation separately from the exact discrete ballistic
center-of-mass trajectory and measures both invariants at 100 ms intervals.

## Per-world disturbances

The native Rust solver accepts a different world-frame wrench for each
free body and each world. The force acts at the center of mass. To apply
a force at an offset, add the moment r × F to the torque. For example,
a 4 N push in +Y at a 5 cm offset in +X produces 0.2 N m about +Z.

```python
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import fixture

world = ContactWorld(fixture(.8), count=2, workers=2)  # or cuda=True
u = [[0., .019, .019]] * 2
world.step(u, 200)
before = world.snapshot()
pushed, control = world.step(
    u, 20, wrenches=[{"payload": [0., 4., 0., 0., 0., .2]}, {}]
)
world.restore(before)
```

Components are Fx, Fy, Fz in N and Tx, Ty, Tz in N m. The vectors are
constant in world axes throughout this call. Recompute at each tick for
a body-fixed load or changing application point. An omitted body gets zero.
Commands are independent of snapshot contents and do not persist.
Use efforts for driven joints. Fixed geometry and links are not valid
wrench targets. This API covers ContactWorld.step and the Rust contact
world, not resident policy rollouts or MJCF imports.

In Rust, World::advance_loaded takes a slice of Wrench indexed by
collider. Use a single entry on the mass-bearing owner and zero on
sibling proxies, links and fixed bodies. An empty slice disables the
additional input. The solver kicks the COM velocity and angular momentum
once per tick before contacts. Midpoint drift preserves free rotation,
but under continuous forcing the split integration is first order.
The CUDA kernel reads loads after the action and inactive-mask blocks.
No extra command bytes are uploaded when loads are omitted.

### Reproduce the audits

Run scripts from outside the checkout using the absolute script paths.
Use the native CUDA wheel with MuJoCo 3.3.1 installed for the first audit.
For the second, use the reference wheel if passing --reference.

```sh
python "$ROOT/scripts/compare_wrenches.py" wrenches.json
python "$ROOT/scripts/grip_disturbance.py" grip.json --cuda --reference
```

The first audit compares 128 seeded boxes at three step sizes with
50 us MuJoCo RK4 integration and checks three contact responses on CPU
and CUDA. The second uses an ideal observation of lateral displacement
(oracle assisted). After a common lift, apply a 50 ms lateral pulse
from -32 to +32 N in 1 N increments. Compare a fixed 19 mm finger
target, an increase to 25 mm after 0.5 mm slip, and a constant 25 mm
target from pulse onset. Each run includes another 300 ms of settling.
Held means center height above 210 mm at all 5 ms samples. Stable also
requires lateral drift at most 10 mm and both pads above 0.01 N at the
last ten samples. The reported pad mean includes post-drop zeros.
These are deterministic stress cases, not an estimate of real-world
success probabilities. Neither setting limits crushing force or models
deformation. Contact forces are impulse/dt in Rust and instantaneous
constraint forces after forward evaluation in MuJoCo.

## Contact sensors and tactile feedback

The native solver exposes six-axis **contact** reactions in SI units at
the most recent physics tick. These exclude joint reactions, gravity,
inertial forces, and external loads that are not transmitted by contact.
They model a net surface contact load, not a wrist strain gauge.

```python
from embuddies.contact import ContactWorld, pad_shear_ratios
from embuddies.cuda_contact_audit import fixture

w = ContactWorld(fixture(.8), count=2)
pads = [dict(body="left", quat=[0,0,0,1]), dict(body="right")]
w.step([[0,.019,.019]]*2, 200, observe=False)
samples = w.sense(pads)  # two worlds x two pads x six values
ratios = pad_shear_ratios(samples, floor=.1)
```

Each entry selects an authored body or one named part via the optional
part key. A compound surface can span several convex cells. For each
contact crossing the selected boundary, Rust sums the reaction impulse
divided by dt and its moment about origin (world metres, default zero).
The unit quaternion quat maps sensor axes into world axes in wxyz order,
default identity. Supply the current origin and rotation for a moving
sensor. Returned component order is Fx, Fy, Fz, Tx, Ty, Tz.
The device batch reuses its last downloaded record, reducing in host Rust.
No additional device readback or physics step is requested. observe=False
skips Python state construction. The sensor API filters observations;
it is not a sandbox for code with access to the entire world.

Use local +X pointing along the compressive force on each finger.
The ratio is the larger of the two shear magnitudes divided by their
respective normal forces. A normal below floor on either side returns
None. This ratio is a loading indicator, not a direct slip measurement.

The grip_disturbance audit also tests four sensor-only policies. At
5 ms intervals they increase the target from 19 to 25 mm once either
ratio reaches 0.5 with both pads loaded above or at 0.1 N. The variants
use the most recent reading, one additional sample of delay, rounding
to 0.1 N, or both effects. No coefficient of friction, disturbance signal
or object position enters this rule. The oracle baseline and scoring
still use object pose. The MuJoCo comparison accumulates world-frame
forces on each pad from all contacts before the same sensor transform.
The audit replays trigger times from logged sensor traces alone.
Each trace contains 70 pre-command samples, starting at pulse onset.
Reported fractions are descriptive of one deterministic fixture only.

### Device-resident contact feedback

Use a fixed sensor layout for a sequence of control decisions. Example
using the fixture above with CUDA and two independent worlds:

```python
from embuddies.contact import ContactWorld, pad_shear_ratios
from embuddies.cuda_contact_audit import fixture

world = ContactWorld(fixture(.8), count=2, cuda=True)
world.step([[0, .019, .019]] * 2, 200, observe=False)
pads = [dict(body="left", quat=[0,0,0,1]), dict(body="right")]

def respond(index, samples):
    rows = []
    for ratio in pad_shear_ratios(samples):
        target = .025 if ratio is not None and ratio >= .5 else .019
        rows.append([0., target, target])
    return rows

stats = world.tactile_rollout(
    pads, respond, horizon=20, steps=5,
    disturbances=lambda i: [dict(payload=[0,4,0,0,0,0]), {}] if i < 10 else None)
```

The policy receives the zero-based control index and a list of six-axis
samples per world from the latest completed tick. The first call reads
the initial state, including any preloading. Return target vectors or
a dictionary containing controls and optionally efforts. Disturbances
are a separate callback returning the same wrench maps as step().
The sampling interval is steps times dt. Readings do not average the
intervening ticks. Sensor transforms stay fixed in world coordinates
for the entire rollout. For moving frames use shorter segments.

On CUDA, the Rust NVPTX kernel sums the last contact impulses in
parallel over worlds and sensors. The Python policy still runs on the
host. Only six doubles per world per sensor are read back at each
control boundary. One full state download commits the final state.
Returned byte counts measure device-to-host payload only. They exclude
uploads, driver overhead and Python object construction. CPU uses a
private copy and reports zero device bytes. Both paths support 1..256
sensors, 1..4096 decisions and 1..512 ticks per decision.

On callback, command or numerical failure the simulator retains its
initial state. Do not mutate the calling world inside callbacks. Side
effects on policy state, logs and random generators are the caller's
responsibility. The CUDA transaction keeps the original device buffer
untouched and rotates two other buffers until final validation.
Recovering a lost GPU context is outside this guarantee.

Run scripts/audit_tactile.py report.json with a native CUDA wheel for
paired measurements of full-state and sensor-only transfers. Add
--reference grip.json to check sampled readings, triggers and final
positions against the previous grip_disturbance.py --cuda audit.
A smaller transfer volume does not imply lower end-to-end latency.

### Native paired-pad reflex

For repeated two-target decisions, use the built-in controller instead
of a Python callback. Both backends execute the same Rust threshold rule.
CUDA runs one decision thread per world before each physics interval.
The Rust host dispatches the kernels, with no interleaved host decisions,
sensor transfers, policy calls, or command uploads. This is a specific
latched contact rule, not an arbitrary policy compiler.

```python
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import fixture

world = ContactWorld(fixture(.8), count=2, cuda=True)
base = [[0., .019, .019]] * 2
strong = [[0., .025, .025]] * 2
world.step(base, 200, observe=False)
pads = [dict(body="left", quat=[0,0,0,1]), dict(body="right")]
result = world.tactile_reflex(
    pads, base, strong, horizon=20, steps=5,
    floor=.1, threshold=.5, confirm=2,
    wrenches=[{"payload": [0,9,0,0,0,0]}, {}], window=(1, 11))
print(result["trigger_indices"])
```

Supply two nonoverlapping sensor selections with fixed world transforms
and two finite target arrays of shape [worlds, joints]. The local +X
axis on each pad points along its compressive reaction. Each decision
uses the last completed tick. Both pads must reach floor N and at least
one must reach the shear/normal threshold. The count resets on any miss.
Once confirm consecutive decisions meet the condition, the alternate
target applies immediately for the rest of that call in that world.
Each new call starts with the base target and a fresh counter. No target
pose, applied disturbance, or friction coefficient is a policy input.
The trigger list contains the zero-based command index or -1.

The optional constant wrench batch applies over the half-open command
interval [begin, stop), or the full horizon if window is omitted.
The same step and horizon limits apply as for tactile_rollout. GPU
commands include an alternate target table, a latch and a counter per
world. The device returns only the first trigger index per world and
the complete final state. Invalid intermediate readings are latched as
errors and the entire batch rolls back. CPU uses a private batch.
The generic callback path remains available for variable commands,
moving disturbances, observation logging, and custom policy logic.

The audit_tactile.py benchmark now rotates through three paths with
six measured rounds after warm-up. It checks exact final observations
and trigger equivalence for all three. Only the two host-decision paths
return full sensor histories. The device decision path has no trace
download. Timing excludes restoring the initial snapshot, and includes
controller setup, Python work and simulation. Transfer counts cover
payload from GPU to host only.

### Imitating two-pad decisions

TactilePolicy fits a binary 6-16-1 ReLU network in Rust using full-batch
Adam and class-balanced binary cross entropy. The inputs are the three
signed force components of each pad, in sensor order. Torques, target
pose, time and applied disturbances are not features. Six training-set
means and inverse scales accompany the parameters. Constant channels
have zero input weights. CPU and CUDA use the same Rust forward pass.
A nonnegative logit selects the alternate joint targets, subject to the
same confirmation and latching rules as the analytic reflex. A learned
policy replaces the analytic contact gate, including its minimum pressure
check. Validate it on the desired contact regime before use. This is
behavior cloning of the trigger, not a continuous controller or PPO.

```python
import json
from pathlib import Path
from embuddies.contact import TactilePolicy

# demos has shape [samples, 2, 6]. labels contains one boolean per pair.
model = TactilePolicy.fit(demos, labels, epochs=300, seed=4511)
path = Path("policy.json")
path.write_text(json.dumps(model.to_dict(), allow_nan=False))
policy = TactilePolicy.from_dict(json.loads(path.read_text()))
result = world.tactile_reflex(pads, base, strong, 20, 5, policy=policy)
```

Run the following from outside the source tree with the native CUDA wheel.
Omit --cuda for CPU-only testing. No reference engine is required.

```sh
python "$ROOT/scripts/audit_tactile_policy.py" base --cuda
python "$ROOT/scripts/audit_tactile_policy.py" augmented --cuda --augment
python "$ROOT/scripts/audit_tactile_policy.py" challenge --cuda --challenge --checkpoint augmented/tactile-policy.json
python "$ROOT/scripts/audit_tactile_policy.py" challenge_base --cuda --challenge --checkpoint base/tactile-policy.json
```

Training uses three friction settings and 33 signed lateral loads, each
sampled until the teacher first switches or 12 decisions elapse. The
optional augmentation adds 16 transformed copies with independent
positive scales and rotations about each pad normal. Labels are verified
against the teacher. These copies are not independent physical trials.
The development sweep reuses the zero-load control and differs otherwise
in lateral forces, density and friction. It was used to diagnose poor
generalization. The challenge changes density, friction, force magnitudes
and adds a vertical component. Evaluate frozen checkpoints there without
refitting. Both sweeps use the same parallel-jaw rig and rigid box.

A separate replay verifies decision indices from the pad samples and the
full final state against the resident execution. Scoring uses privileged
payload position, plus signed compressive reactions above 0.01 N on both
pads over the last ten samples. Scores require the center to stay above
210 mm with at most 10 mm lateral drift at 5 ms samples. Report mean pad
load over all samples, including losses of contact. A strong fixed target
is an essential baseline because the rigid model does not penalize object
damage. This benchmark does not establish real-robot transfer.
