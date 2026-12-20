# Articulated constraint tests

Build the engine alone with `cargo build --release --locked -p emb-cli`. To include CUDA kernels set `EMB_CUDA_BUILD=1` for the build. The offline oracle is MuJoCo 3.3.1. Run `python scripts/compare_kernel.py /path/to/emb report.json --cuda`. Omit the switch for a CPU comparison. The test runs two identical lanes and checks both against each other. Only the test harness imports MuJoCo.

## Model contract

- A joint with type `compound` takes an ordered `axes` array of two to six hinge or slide records. Every axis has its own axis vector, limits and drive parameters. Frames share a pivot and compose in local order. Only the last frame carries the rigid body's inertia. The intermediate names use the body ID and a zero-based colon suffix. The last coordinate keeps the body name. A singular initial mass matrix is rejected. This representation can have coordinate singularities and is not a quaternion ball joint.
- Up to four scene-level `pins` constrain driven links at coincident local points. Each pin takes `a`, optional `b`, and local vectors `local_a`, `local_b` in metres. Omitting b fixes the second point in world space. The home gap must be at most 1 micrometre. The solver projects a regularized three-row block using the articulated mass factors during contact and stop iterations. It applies 20% positional correction per tick. The rigid connection is distinct from the compliant reference. Free-body endpoints, welds, and arbitrary equality constraints are outside this implementation.
- `friction_mix` can be set to `max` to combine sliding coefficients using the larger value. Omit it to retain prior defaults. The pyramid path already takes the larger value. No fixture-specific material fitting is used.
- The packed contact device row has a new 34-word trailer. Recreate device batches from scenes, and never pass older packed device data to this build.

## Measurements

Run both commands with the same authored scene. Use `emb simulate` for per-control-boundary pin errors and `emb batch` for parallel steps. The paired examples are in `examples/fourbar.json` and `examples/fourbar-actions.json`.

The 16 cases cover 3 multi-axis bodies, 6 four-bar geometries or timesteps, 3 coupled slide fixtures (wall, stop, simultaneous), 3 mixed friction pairs and one 100,000-step pendulum. Time steps are 1 ms except in the asymmetric four-bar sweep (0.5, 1 and 2 ms). Peaks are sampled at control boundaries. The pendulum records every 200 steps. The reference uses Euler and its default contact and equality regularization. Rigid contact impulses and compliant reference forces need not agree. The sliding test gates position, not velocity. The coupled slide tests gate closure and excitation, not agreement with soft limits.

Do not infer real-robot safety, complete MJCF support or equivalence of constraint solvers from these tests.
