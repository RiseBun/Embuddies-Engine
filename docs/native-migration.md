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
3. After drive damping and follower reduction, factor_ld eliminates children
   first. The diagonal stores D and the strict lower triangle stores L in
   M = L^T D L. ld_solve reuses that factor for impulse response, joint stops
   and constraints. This adaptation of mj_factorI and mj_solveLD uses dense
   storage and skips zero multipliers. There is no sparse CSR allocator.
4. pins.rs builds a coupled Schur system for bilateral rows. It factors
   once per contact interval, then projects against updated velocities
   alongside the contact and joint limit iterations. mj_port.rs supplies
   quaternion and polynomial residuals and the default pyramid impedance.

## Remaining subsystem boundaries

| Upstream area | Current native path | Work needed for parity |
|---|---|---|
| core_smooth, inverse | Tree recursion, hinge and slide coordinates, floating rigid bodies | Minimal ball and free coordinates inside arbitrary articulated trees, sparse storage |
| core_constraint, solver, island | Coupled bilateral blocks and velocity impulses | Compliant welds, tendon and flex equalities, global convex solve, island scheduling |
| collision_driver, collision_convex, collision_sdf | Native primitive and convex contacts | Broader mesh manifolds, height fields and SDF parity |
| forward, passive, sensor | Semi-implicit stepping, drives, native tactile and cameras | Actuator state dynamics, additional integrators, sensor noise and latency |
| user, xml, io | Native scene compiler and import paths | MJCF defaults, includes, assets and full model round-trip |
| derivative, ray, vis, render | Existing native queries and Studio | Dynamics derivatives, ray and renderer feature parity |

The optional research reference backend remains separate. Do not make
MuJoCo, Blender or Isaac Lab required dependencies of standalone builds.
Use the workspace suite plus both comparison scripts in [constraints](constraints.md)
at migration boundaries. Keep reference deviations visible even when the
native invariant tests pass.
