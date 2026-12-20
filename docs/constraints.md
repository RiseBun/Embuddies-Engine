# Articulated constraint tests

Build the engine alone with `cargo build --release --locked -p emb-cli`. To include CUDA kernels set `EMB_CUDA_BUILD=1` for the build. The offline oracle is MuJoCo 3.3.1. Run `python scripts/compare_kernel.py /path/to/emb report.json --cuda`. Omit the switch for a CPU comparison. The test runs two identical lanes and checks both against each other. Only the test harness imports MuJoCo.

## Model contract

- A body joint of type `ball` attaches a quaternion rigid body to the world. Optional local `anchor` and world `pivot` default to the local origin and its initial world location. The state contains position then unit quaternion (wxyz), COM velocity then world angular velocity. This is a constrained rigid body with no scalar servo. See [spherical.json](../examples/spherical.json).
- Scene `equalities` accept `connect`, `weld` or `joint` with endpoint IDs `a` and optional `b`. With no b the target is world. A connect uses local_a and local_b in metres. Legacy pins remain point constraints. Weld fixes the initial relative orientation and infers local_b at home if omitted. See [weld-chain.json](../examples/weld-chain.json).
- A joint equality uses five ascending `polycoef` coefficients on displacement of b from home to prescribe displacement of a from home. The endpoints are independent scalar axes. Initial residuals must be within 1e-6. Capacity is eight blocks, including one for each ball, two for each weld. The coupled rigid solver corrects 20% of position error per step.
- The pyramid contact response accepts a positive scene `impratio`. Simulation output reports interval mean normal loads and part forces in newtons. Equality residuals use metres, scalar joint units, or the vector part of the relative error quaternion for angular blocks.
- Run `python scripts/compare_equalities.py /path/to/emb equalities.json --cuda` for loads and generalized constraints. For weld chains the report includes tip deviations against both compliant welds and a rigidly attached MuJoCo assembly. Only the rigid comparison gates rigid accuracy. See [native migration](native-migration.md).
- Up to four scene-level `pins` constrain driven links at coincident local points. Each pin takes `a`, optional `b`, and local vectors `local_a`, `local_b` in metres. Omitting b fixes the second point in world space. The home gap must be at most 1 micrometre. The solver projects a regularized three-row block using the articulated mass factors during contact and stop iterations. It applies 20% positional correction per tick. The rigid connection is distinct from the compliant reference. Free-body endpoints, welds, and arbitrary equality constraints are outside this implementation.
- `friction_mix` can be set to `max` to combine sliding coefficients using the larger value. Omit it to retain prior defaults. The pyramid path already takes the larger value. No fixture-specific material fitting is used.
- The packed contact device row has a new 34-word trailer. Recreate device batches from scenes, and never pass older packed device data to this build.

## Measurements

Run both commands with the same authored scene. Use `emb simulate` for per-control-boundary pin errors and `emb batch` for parallel steps. The paired examples are in `examples/fourbar.json` and `examples/fourbar-actions.json`.

The 16 cases cover 3 multi-axis bodies, 6 four-bar geometries or timesteps, 3 coupled slide fixtures (wall, stop, simultaneous), 3 mixed friction pairs and one 100,000-step pendulum. Time steps are 1 ms except in the asymmetric four-bar sweep (0.5, 1 and 2 ms). Peaks are sampled at control boundaries. The pendulum records every 200 steps. The reference uses Euler and its default contact and equality regularization. Rigid contact impulses and compliant reference forces need not agree. The sliding test gates position, not velocity. The coupled slide tests gate closure and excitation, not agreement with soft limits.

Do not infer real-robot safety, complete MJCF support or equivalence of constraint solvers from these tests.
