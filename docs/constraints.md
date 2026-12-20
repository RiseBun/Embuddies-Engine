# Articulated constraint tests

Build the engine alone with `cargo build --release --locked -p emb-cli`. To include CUDA kernels set `EMB_CUDA_BUILD=1` for the build. The offline oracle is MuJoCo 3.3.1. Run `python scripts/compare_kernel.py /path/to/emb report.json --cuda`. Omit the switch for a CPU comparison. The test runs two identical lanes and checks both against each other. Only the test harness imports MuJoCo.

## Model contract

- A body joint of type `ball` attaches a quaternion rigid body to the world. Optional local `anchor` and world `pivot` default to the local origin and its initial world location. The state contains position then unit quaternion (wxyz), COM velocity then world angular velocity. This is a constrained rigid body with no scalar servo. See [spherical.json](../examples/spherical.json).
- Scene `equalities` accept `connect`, `weld` or `joint` with endpoint IDs `a` and optional `b`. With no b the target is world. A connect uses local_a and local_b in metres. Legacy pins remain point constraints. Weld fixes the initial relative orientation and infers local_b at home if omitted. See [weld-chain.json](../examples/weld-chain.json).
- A joint equality uses five ascending `polycoef` coefficients on displacement of b from home to prescribe displacement of a from home. The endpoints are independent scalar axes. Rigid point anchors must coincide within 1 micrometre. Capacity is eight blocks, including one for each ball, two for each weld. The coupled rigid solver corrects 20% of position error per step.
- The [pyramid and elliptic contact responses](elliptic.md) accept a positive scene `impratio`. Simulation output reports interval mean normal loads and part forces in newtons. Equality residuals use metres, scalar joint units, or the vector part of the relative error quaternion for angular blocks.
- Run `python scripts/compare_equalities.py /path/to/emb equalities.json --cuda` for loads and generalized constraints. For weld chains the report includes tip deviations against both compliant welds and a rigidly attached MuJoCo assembly. Only the rigid comparison gates rigid accuracy. See [native migration](native-migration.md).
- `friction_mix` can be set to `max` to combine sliding coefficients using the larger value. Omit it to retain prior defaults. Each regularized cone already takes the larger value. No fixture-specific material fitting is used.
- The packed contact device row has a new 191-word trailer. Recreate device batches from scenes, and never pass older packed device data to this build.

## Compliant bilateral constraints

Use `emb simulate examples/compliant-chain.json actions.json --stride 1` with a
JSON array of motor targets such as `[[0.0],[0.1],[0.2]]`. The corresponding
rigid fixture is `examples/weld-chain.json`. For a compliant connection on
a new scene, add either of these fields to an equality:

```json
{
  "type": "weld", "a": "shaft", "b": "segment1",
  "local_a": [0.18, 0, 0], "torquescale": 1,
  "solref": [0.02, 1],
  "solimp": [0.9, 0.95, 0.001, 0.5, 2]
}
```

- Omitting both solver fields retains the rigid mode. Providing just one uses
  the displayed default for the other. These options work for connect, joint
  and weld. Soft connections may start with a nonzero gap.
- Positive solref specifies a time constant in seconds and damping ratio.
  The time constant is floored at twice the timestep. Nonpositive entries
  specify negative stiffness and damping. Mixed formats are rejected.
- solimp is the low and high impedance, width, midpoint and power. Width
  must be nonnegative. Power supports 1 through 64 including fractional values.
  Impedance endpoints and midpoint are clamped to [0.0001, 0.9999].
- A weld uses one impedance for all six residuals. Nonnegative torquescale
  multiplies the orientation residual and its Jacobian. At zero the angular
  rows exert no torque. Home inverse weights use the body COM or scalar DOF.
- The optional scene field `"rotation_integrator":"euler"` applies the free
  rigid body's gyroscopic acceleration before constraint impulses and uses
  quaternion exponential drift. The default `midpoint` retains the original
  torque-free drift. This option does not change the articulated integrator.
- The Schur solve includes the accumulated regularization impulse on every
  contact iteration. Split impact events integrate the soft response only
  once per outer tick. When rigid and soft equality blocks coexist, the
  system uses the joint damping-adjusted mass throughout the solve.

Run `python scripts/compare_compliance.py /path/to/emb report.json --cuda`
for three profiles of joints, connects and weld chains and four mixed
pyramidal-contact cases. Peak coordinate compares the full sampled qpos
vector with MuJoCo. The CPU force comparison uses interval means. The CUDA
check samples poses and velocities against the CPU backend, not forces.
The script tests nonzero torque scales and body anchors. Site welds,
explicit relative rotations and tendon equalities are outside this suite.

## Measurements

Run both commands with the same authored scene. Use `emb simulate` for per-control-boundary pin errors and `emb batch` for parallel steps. The paired examples are in `examples/fourbar.json` and `examples/fourbar-actions.json`.

The 16 cases cover 3 multi-axis bodies, 6 four-bar geometries or timesteps, 3 coupled slide fixtures (wall, stop, simultaneous), 3 mixed friction pairs and one 100,000-step pendulum. Time steps are 1 ms except in the asymmetric four-bar sweep (0.5, 1 and 2 ms). Peaks are sampled at control boundaries. The pendulum records every 200 steps. The reference uses Euler and its default contact and equality regularization. Rigid contact impulses and compliant reference forces need not agree. The sliding test gates position, not velocity. The coupled slide tests gate closure and excitation, not agreement with soft limits.

Do not infer real-robot safety, complete MJCF support or equivalence of constraint solvers from these tests.
