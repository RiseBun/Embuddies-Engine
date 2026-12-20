# Native dynamics migration

The reference checkout is independent of this workspace. Restore it anywhere
outside the project with the commands below. A normal engine build never
downloads, links or executes the reference.

```sh
git clone --depth 1 --branch 3.3.1 https://github.com/google-deepmind/mujoco.git mujoco-3.3.1
git -C mujoco-3.3.1 rev-parse HEAD
git -C mujoco-3.3.1 rev-parse 'HEAD^{tree}'
```

Expected commit `a209134315dda126a714529bfa80f7478902644d`, tree
`55f149a976e2cf03a5c718e7e68092b04164e5fd`. See [attribution](../THIRD_PARTY.md).
The snapshot has 34 C translation units under src/engine alone. Tracking
a port by file count would obscure differences in supported functionality.

## Execution path

The default CLI compiles the scene to a native World. The same equations are
included in the CPU crate and in the no_std NVPTX translation unit. Each
world owns its integration state. No FFI calls occur in the following path.

1. Frames carry world-space joint axes, angular velocity and bias acceleration.
2. smooth.rs combines the reverse passes of mj_crb and mj_rne. Each child
   contributes its inertia and wrench at the parent pivot. A mass column
   visits only ancestors. The old repeated ancestor-pair projection is
   compiled only in tests. Assembly is quadratic on a chain including matrix
   initialization. For inverse torque queries the separate forward/backward
   recursion takes linear work and needs no mass matrix.
3. sparse.rs computes the structural lower triangle using ancestor paths,
   cross-branch follower merges and symbolic fill. A bit mask per row
   gives packed entry offsets by population count. CPU models cache this
   structure and allocate exactly the required numeric entries. CUDA builds
   it per world and reserves at most a packed triangle. After drive damping
   and follower reduction, reverse LDL eliminates children first. Joint
   stops, impulse response and equality projections reuse the factor.
   Small independent systems and the Schur complement remain dense.
4. pins.rs builds a coupled Schur system for bilateral rows. It factors
   once per contact interval, then projects against updated velocities
   alongside the contact and joint limit iterations. mj_port.rs supplies
   quaternion and polynomial residuals and [pyramid and elliptic impedance](elliptic.md).

## Articulated inertia queries

Run `emb inertia examples/fourbar.json` for the home matrix. Supply a second
JSON file to choose a pose and apply the operator to several vectors:

```json
{"q":[0.1,0.0,0.1],"vectors":[[1,0,0],[0,1,0],[0,0,1]]}
```

The output lists scalar joint names in coordinate order. Each lower entry
is a zero-based row, column and value. Mirror off-diagonal terms for a full
matrix. Each vector returns M x, M^-1 x and D^-1/2 L^-T x under the names
`multiply`, `solve` and `solve_half`. The last result has squared norm
x^T M^-1 x. One pose uses a single numeric factor for all right-hand sides.

The Rust API is `Model::mass_operator(&q)` or `World::mass_operator(&q)`.
It includes armature inertia, before actuator damping, follower projection,
contacts and equality constraints. Floating and anchored quaternion bodies
are reported separately as excluded. A world without scalar axes is rejected
by the CLI. This API does not return a constrained effective inverse mass.

The offline check `python scripts/compare_inertia.py /path/to/emb` compares
lower-triangle size and entries, products and both solves against MuJoCo
3.3.1 on chains and binary and four-way trees through 64 scalar coordinates.
The Rust tests independently form the dense P^T M P for cross-tree mimics.

## Remaining subsystem boundaries

| Upstream area | Current native path | Work needed for parity |
|---|---|---|
| core_smooth, inverse | Tree recursion, hinge and slide coordinates, floating rigid bodies | Minimal ball and free coordinates inside arbitrary articulated trees, larger trees beyond the 64-axis CPU and 12-axis CUDA limits |
| core_constraint, solver, island | Coupled rigid and compliant constraints with velocity impulses | Site welds, tendon and flex equalities, global convex solve, island scheduling |
| collision_driver, collision_convex, collision_sdf | Native primitive and convex contacts | Broader mesh manifolds, height fields and SDF parity |
| forward, passive, sensor | [Four integration modes](time-integration.md), drives, [fixed and spatial tendons](tendons.md), native tactile, cameras and [16 sensor types](sensors.md) | Actuator state dynamics, sparse nonsymmetric LU, sensor noise and latency |
| user, xml, io | Native scene compiler, URDF and [partial MJCF](mjcf.md) | Full default and asset semantics, floating hierarchies and round-trip |
| derivative, ray, vis, render | Existing native queries and Studio | Dynamics derivatives, ray and renderer feature parity |

The optional research reference backend remains separate. Do not make
MuJoCo, Blender or Isaac Lab required dependencies of standalone builds.
Use the workspace suite plus both comparison scripts in [constraints](constraints.md)
at migration boundaries. Keep reference deviations visible even when the
native invariant tests pass.
