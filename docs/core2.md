# Physics Core 2.0 compatibility preview

Target: MuJoCo 3.3.1, commit a209134315dda126a714529bfa80f7478902644d.
See THIRD_PARTY.md and licenses/MuJoCo-3.3.1.txt. The safe Rust crate
emb-core2 runs independently of the reference installation. Existing
simulate, Studio and CUDA batch commands still use the prior engine.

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
MuJoCo library dependency. Studio and batch still use the earlier engine.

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
Contact uses explicit pairs, zero margins, condim 1 or isotropic pyramidal
3, soft constraints and a converged dual projected Gauss-Seidel solve.
No warm start. Solver failure leaves the input state unchanged.

This is a subset of compiled arrays, not the full mjModel or mjData arena.
Limits: 512 velocities, 10000 bodies, 1024 active constraint rows. No MJCF
compiler in Core 2, automatic broad phase, other shapes, equality or limit
constraints, actuator dynamics, tendons, flex, plugins or sensor pipeline.
Do not feed arbitrary XML through model_fields and assume full simulation.
It extracts only the fields used by the controlled comparisons.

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
