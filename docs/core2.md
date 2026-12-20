# Physics Core 2.0 compatibility preview

Target: MuJoCo 3.3.1, commit a209134315dda126a714529bfa80f7478902644d.
See THIRD_PARTY.md and licenses/MuJoCo-3.3.1.txt. The safe Rust crate
emb-core2 runs independently of the reference installation. The desktop editor, simulate and legacy batch use the prior engine.

## Reproduce from a clean full upstream checkout

Use the matching Python mujoco==3.3.1, NumPy, tree-sitter, tree-sitter-c,
tree-sitter-cpp, a C compiler, stable Rust and rustfmt for development.

    python scripts/core2_inventory.py ../mujoco-3.3.1
    python scripts/core2_layout.py ../mujoco-3.3.1 --cc cc
    cargo test --locked -p emb-core2
    cargo build --locked --release -p emb-cli
    python scripts/compare_core2.py target/release/emb --export vectors.gz
    python scripts/replay_core2.py target/release/emb vectors.gz

core2-inventory.json maps function definition candidates to file, line,
symbol, SHA256 and Rust implementation. Macro expansion and C++ parser
recovery can affect counts. The api map tracks planned public surface.
A mapped name means a Rust counterpart exists, without implying binary
interoperability. Field flags indicate selected records. ABI assertions
check 64-bit layout and enum values against generated C probes.

## Protocol

Run emb core2 with one JSON request per line. Example:

    {"op":"position","types":[1],"qpos":[1,0,0,0],"qvel":[0,0,1],"dt":0.002}

Joint codes are free=0, ball=1, slide=2, hinge=3. Output contains normalized
start, integrated position and finite-difference velocity. For op=state
supply dimensions (nq, nv, na, nu, nbody, neq, nmocap, nuserdata, npluginstate), full (flattened
integration state), mask and optionally set (packed replacement). See
scripts/compare_core2.py for exact fixtures. Invalid inputs terminate the
stream with an error. Keyframe storage uses a packed Rust row internally.

All 8192 masks are compared on one mixed model. Pose tests cover 256
inputs with absolute tolerance 1e-10. Neither covers the full model space.

## Rigid-body step preview

Run `emb core2 < examples/core2-step.jsonl` in a shell with input redirection.
The example uses one vertical degree of freedom. Its two steps under gravity
should give velocities -0.0981 and -0.1962 m/s. This entry point has no
MuJoCo library dependency. The main 3D workspace and batch still use the earlier engine.

Each step request supplies a compiled model and a sequence of generalized
force vectors, one per step. Optional qpos/qvel default to qpos0 and zero.
The result contains the initial forward pass plus [time, qpos, qvel] after
each step. Optional probe_body and world point request a translational
Jacobian (one row per DOF). The smooth operation returns only rigid stages.
See scripts/compare_step.py for joint and contact field definitions. Body 0
is the inertial world. Bodies must be topologically ordered, with joints
grouped by body, SI units and unit quaternions in wxyz order. Pair inputs
carry precombined material properties and home inverse weights. A plane is
specified by a local unit normal and ra=0. Omit normal for sphere pairs.

The implementation follows MuJoCo 3.3.1 COM-frame kinematics, CRB and
Newton-Euler recursions. Mass output is dense. Symmetric solves use the
ancestor-sparse reverse LDL factorization. The nonsymmetric implicit solve
uses dense pivoted elimination and polarization of the velocity-quadratic
bias instead of upstream derivative kernels. Modes 0/1/2/3 are Euler,
RK4, implicit and implicitfast. Applied forces are constant within a step.
Contact uses explicit pairs with precombined properties and zero margins.
No warm start. Solver failure leaves the input state unchanged.

This is a subset of compiled arrays. Limits are 2048 velocities, 10000 bodies,
1024 PGS rows and 16384 primal rows, subject to workspace capacity.

## Native 3D Studio and batch execution

Run `emb studio --core2 --open` or add `--cuda-physics 0` for CUDA.
Orbit and zoom in WebGL2, edit MJCF and controls, compare lanes, scrub
and export the trajectory. Physics runs in the binary. Browser graphics
and CUDA physics are independent. Plain studio XML opens here when
supported. The embedded example is examples/core2-servo.xml.

For JSON lines on `emb core2`, use op=rollout, backend=cpu or cuda,
device=0, xml and lanes. Each lane supplies state [q..., v...] and
commands, one [generalized forces..., controls...] per step. See
scripts/compare_core2_batch.py for executable requests. CUDA assigns
one thread per world and advances in batches of up to eight steps.
Unsupported packed features return errors. No CPU retry occurs.

Both targets compile shared Rust dynamics for 1-16 hinge/slide DOFs,
32 bodies including world, 32 stateless drives, 16 fixed tendons and
16 candidate rows (two per limited joint). Contact support is limited
to zero-margin frictionless sphere-plane and sphere-sphere pairs with
default solver parameters. Stateful drives, equality constraints,
ball/free joints and the full compiled-array solver are outside this
batch path.

### Direct model files

With `emb core2`, send one JSON object per line. Example for a
single slide joint without controls:

```json
{"op":"step","file":"model.xml","forces":[[0.0],[0.1]]}
```

Only the CLI accepts a filesystem path. Inline XML cannot open local
files. The file reader confines includes and mesh paths to the model
directory, with a 4 MiB root XML and 32 MiB dependency budget.
Use trusted XML and assets. Texture rendering is outside this audit.

The general CPU path supports 2048 velocities (dense storage), freejoint,
scalar joints, nested defaults and childclass, frames, bounded replication,
compound primitive inertia, noncolliding mesh inertia, slider-crank
transmissions without velocity feedback, fixed tendons and a subset of
joint, connect and weld equalities. Box pairs use separating axes and
clipping. Capsule pairs use closest spine points. Bounds for unsupported
mixed shapes can reject a step. Packed CUDA limits above are unchanged.

### Compiled arrays

scripts/compare_interactions.py documents exact field names and extracts
only the supported parameters from controlled test models. Do not use it
as a general MJCF converter. In addition to the original sphere paths:

* Pair shape may encode a box, cylinder or capsule against a plane.
  A sphere can also contact a box or capsule. For a hull provide vertices
  local to B, its bounding radius and optionally other vertices local to
  A for hull-hull contact. Plane-hull uses an exhaustive vertex scan.
  Discrete GJK/EPA returns one witness pair using exhaustive simplex
  projection and horizon expansion. Degeneracy or nonconvergence may
  return an error. Arbitrary mesh topology and continuous collision
  detection are not supported.
* Rules describe scalar limits, quartic joint equalities, body connect
  and weld constraints. Provide compiled inverse weights and anchors.
  Solver choices are pgs (default), newton and cg. Set elliptic=true
  with a primal solver for isotropic three-dimensional friction. The
  primal solvers use dense Hessian or mass preconditioning, bracketed
  line minimization and a residual test. These differ from the upstream
  factor updates, line search and stopping policy. The CG recurrence
  protects its denominator at the smallest positive normal f64.
* Scalar drives use affine gain/bias triples, signed gear, optional
  control/force/activation bounds, dynamics 0/1/2/3 for direct,
  integrator, filter and filterexact, and optional early activation.
  The optional act vector stores only stateful drives in order.

Newton still assembles a dense Hessian. The Rust solver finds nonzero
blocks and factors them with sparse reverse Cholesky. This does not
implement upstream constraint islands or factor updates. Remaining work includes
full defaults, replicated references, model attachment, general mesh
contacts, solver convergence, fluids, muscle, flex, plugins and sensors.

Raw XML audit against the pinned model directory: 5 of 55 dynamic
models match all 64 steps (absolute tolerance 1e-8), 49 unsupported,
1 nonconverged, 5 additional static. The separate upstream test directory
has 5 passes, 126 unsupported, 2 nonconverged, 36 static and 9 reference
rejections. These are compatibility inventories. The regression gate
checks all previous passes and new trajectory mismatches. Unsupported
and nonconverged cases remain open and never count as passes.

```
python scripts/audit_core2_models.py emb /path/to/mujoco/model models.json raw.gz
python scripts/audit_core2_models.py emb /path/to/mujoco/test tests.json
python scripts/audit_core2_models.py emb /path/to/mujoco/model raw.gz --replay
```

Replay reads the original source files for successful cases and checks
their exported numerical targets without the Python MuJoCo package.
Use the same upstream revision on both hosts.

```
python scripts/compare_core2_batch.py emb batch.gz --export
python scripts/compare_core2_batch.py emb batch.gz --cuda
python scripts/audit_core2_studio.py emb --cuda
```

### Regression

    python scripts/compare_interactions.py target/release/emb --export interactions.gz
    python scripts/replay_step.py target/release/emb interactions.gz
    python scripts/audit_core2_studio.py target/release/emb

The 112 cases compare initial acceleration, constraint and actuator
forces, contact count, activation and state histories, plus sensor
samples on the XML cases. The reference uses MuJoCo's Newton solver
at tight tolerance as the common target for all solver variants.
This tests outcome agreement rather than identical solver iterations.
The original official XML audit below still covers rigid stages only.

## Differential validation

    python scripts/compare_step.py target/release/emb --export step.gz
    python scripts/compare_smooth.py target/release/emb ../mujoco-3.3.1/model smooth.gz
    python scripts/replay_step.py target/release/emb step.gz
    python scripts/replay_step.py target/release/emb smooth.gz

The first suite spans 32 trajectories of 128 steps: four integrators,
four mixed-tree seeds and four primitive contact configurations per mode.
The second uses the official Python compiler and tests only rigid stages
at one perturbed pose per model. It freezes mocap inputs at reset and does
not exercise plugin, flex or tendon dynamics. Both use an absolute error
gate of 1e-8. See core2-models.txt for the per-file selection record
(nv, mocap count, plugin count, flex count and disable flags on skipped rows).
