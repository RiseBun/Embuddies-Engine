# Third-party notices

MuJoCo 3.3.1, Copyright 2021 DeepMind Technologies Limited.
Apache License 2.0. Upstream https://github.com/google-deepmind/mujoco/tree/a209134315dda126a714529bfa80f7478902644d

Modified for Embuddies: selected routines were translated and adapted to
Rust fixed-size arrays and shared CPU/NVPTX execution in
engine/crates/emb-dynamics/src/mj_port.rs, smooth.rs and sparse.rs. The sparse solver uses packed row masks and symbolic fill. Composite rigid body and recursive Newton-Euler passes use world axes and moving joint origins. The angular Jacobian uses
world-frame angular velocities. The contact impedance helper specializes the
default quadratic profile. compliance.rs adapts equality impedance, reference
acceleration and home inverse weights to the native impulse formulation. The engine uses its own impulse solve.

tendon.rs and wrap.rs adapt tendon path Jacobians, spring forces and
sphere/cylinder wrapping to allocation-free CPU and NVPTX code.

mjcf.rs and mass.rs adapt reference-frame transformations, shell and legacy
mesh mass properties to native indexed geometry and full inertia tensors.

fluid.rs adapts the inertia-box fluid model and its velocity derivatives
to world-space rigid bodies and articulated Jacobians.

inertia.rs adapts position actuator damping ratios to joint-space gains.

emb-core2 adapts engine_support.c state operations and joint position
arithmetic, engine_util_spatial.c quaternion operations and the public
MuJoCo header declarations (generated Rust layouts and constants).

emb-core2/src/step.rs and step/ adapt rigid-body kinematics, COM-frame
inertias, CRB, RNE, sparse factorization, passive joint forces, contact
regularization, primitive collision and time stepping from the engine files
below. Modified storage, implicit derivative and solver details are in docs/core2.md.

Core 2 also adapts joint actuator dynamics, velocity derivatives,
joint/limit/connect/weld rows, primitive contacts, discrete convex support
and EPA witness reconstruction, Newton and CG solver equations from the
listed sources. The Rust simplex projection, line search and storage differ.

The Core 2 packed Rust CPU/PTX path adapts the same spatial algebra,
joint transmissions, integration and constraint formulas for fixed-capacity
worlds. The sparse Newton factor and graph decomposition adapt the reverse
factorization and connected component algorithms below. Solid inertia and
volume use the upstream primitive definitions.

Upstream files and Git blob IDs:
- src/user/user_objects.cc d609621c8fed56d8fae5d2d27a752bf434e6b83b
- src/engine/engine_island.c 9a8be763420e62192793131d33bcd22f69019587
- src/engine/engine_util_solve.c 11889667058403de0035a88856f0f35193a3a7f1
- src/engine/engine_collision_box.c d4e78f00f8b740f199909faa9c0c67cc4e5ae490
- src/engine/engine_collision_convex.c 16b3b05c82c9df5ded08c21a5e7952eb6c8adc56
- src/engine/engine_collision_gjk.c 3c2df6c3d6f327e7cf7f24dea09094679848c9c0
- src/engine/engine_collision_primitive.c db6a6c14a0a86c0595e7f090859a1ee6bb3103ef
- src/engine/engine_solver.c f23d8bf5ad4f05d7664cbf3d3a700065bd01419c
- src/engine/engine_support.c 4f5d06af3a353b32c12f31cbf3cfbbd55d34255a
- src/engine/engine_setconst.c eece506c164b1abed8ad625e7025a655517b8156
- src/engine/engine_derivative.c deb2c0c9316c6049f8b257665427fe3defe4d6fd
- src/user/user_mesh.cc f999fc9a746124582c9b8fd77c487db68b85931b
- src/engine/engine_util_misc.c 528b8f21af6e3f869d104c2c43a7c3b2da1efc65
- src/engine/engine_setconst.c eece506c164b1abed8ad625e7025a655517b8156
- src/engine/engine_core_smooth.c 0bb97dc7a3bed2f09a244f09225104f595212a0a
- src/engine/engine_util_spatial.c dda47cf6dc63a61abbbf8b619faa9829804b2d84
- src/engine/engine_core_constraint.c 47918d48713e8775aa4fd5f76abbf85e2da5f663
- src/engine/engine_sensor.c 936dc0851103d15af7e3f465128498f9943b5759
- src/engine/engine_forward.c 5771db32c5eb53668a7b0b382f3647b78df0fafd
- src/engine/engine_passive.c 40296906969313d46c92d8091f85703622eab16f

The standalone executable includes this notice and the upstream license.
Use emb --licenses to print them. See licenses/MuJoCo-3.3.1.txt in source.

Core 2 also adapts parts of MuJoCo 3.3.1 xml_native_reader.cc,
user_objects.cc, user_util.cc, engine_collision_box.c,
engine_collision_driver.c, engine_util_misc.c and engine_core_smooth.c
for defaults, replication, inertia, contact manifolds and transmissions.
Copyright 2021 DeepMind Technologies Limited. Apache-2.0, modified Rust
implementation. See licenses/MuJoCo-3.3.1.txt.
