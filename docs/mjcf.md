# Native MJCF import

The standalone program reads UTF-8 MJCF with the Rust scene compiler. It does
not invoke MuJoCo, a Python interpreter, Blender or Isaac Lab. Keep the
source XML. An export is an editable native scene, not a lossless MJCF
round trip.

## Quick start

Choose **打开场景 / MJCF / URDF** in Studio, select the main XML first,
and include any sidecar files in the same selection. Studio uses the first
XML or MJCF file as the root and resolves uploaded assets by basename.
Files must have distinct basenames. Studio never fetches arbitrary paths
from the host. The CLI accepts nested local files under the source directory
and rejects absolute paths and parent traversal. Keep assets in this tree.

From the repository root, substitute the path to the standalone executable
for `emb`. Output files and frame directories should be new.

```sh
emb mjcf examples/gantry.xml gantry.json
emb studio examples/gantry.xml --open
emb simulate examples/gantry.xml examples/gantry-actions.json --stride 10 --frames frames --studio
emb batch examples/gantry.xml examples/gantry-actions.json --worlds 3 --stride 10
emb inertia examples/gantry.xml
```

The preview folder places the XML and actions next to the executable.
On Windows PowerShell run
`./Embuddies.exe studio gantry.xml --actions gantry-actions.json --stride 10 --open`.
Use `desktop --open` and load the scene to edit it. The CLI also takes
XML directly in `edit`. For example use a patch file containing

```json
{"ops":[{"op":"part","body":"rail","part":"carriage","value":{"rgba":[0.2,0.5,0.9,1]}}]}
```

Inspect `mjcf.warnings`, `mjcf.original_names` and `mjcf.joints` in
the generated JSON. The compiler sanitizes node identifiers for Studio.
The `simulate` first record lists native joint order. Supply one action
per scalar **joint** in that order, including zeros for passive joints.
Actuator declaration order is not the input order. One motor, velocity
or position actuator may address a scalar axis. Unit and non-unit gear,
input ranges and symmetric force ranges are supported. Limit controls
to declared ranges for batch and Studio. The model applies gain and
feedback to the joint, independently of the mechanical joint limits.

See [wind, fluid drag, scalar springs and actuator parameters](fluid.md).

## Scope and differences

- Includes, nested default classes, local body hierarchies, childclass,
  degree/radian angles, xyz Euler, quaternion, axis-angle and z-axis frames.
  Traversal composes fixed frames and shifts the native origin to the pivot.
  Welded children contribute their mass and inertia to their moving owner.
- Box, sphere, cylinder, capsule, static plane, OBJ, STL and [inline mesh assets](mesh-assets.md). Planes use a
  finite slab. Capsule contact uses a cylinder and two spheres. The inertial
  tensor uses the analytical solid capsule formula. Mesh contact uses convex
  hulls. Textures, transparency and material shading are not reproduced.
  Explicit inertias and capsule assemblies lock mass-changing edits.
- Hinge, slide, co-located compound axes, independent free and world-anchored
  ball bodies. Connect, weld and polynomial joint equalities. Ball coordinates
  use a constrained rigid body. Unlimited scalar travel has native bounds.
  Joint stops, exclusions and friction models differ from MuJoCo. Use
  [Euler, implicitfast, implicit or RK4](time-integration.md) with [pyramidal or elliptic contacts and collision masks](elliptic.md). Gravity is per scene on CPU and
  per lane for CUDA contact simulation. The joint-only CUDA path retains
  the standard-gravity restriction.
- [Fixed and site-based tendons](tendons.md) with pulley branches, spring dead bands, damping, armature and scalar drives.
- Unsupported areas include floating-base articulated children, muscle
  actuators, wrapping beyond [sphere and cylinder guides](wrap.md) and tendon constraints, flex models, custom plugins, sensors outside the [native set](sensors.md),
  keyframes, optional mesh normal and UV attributes and MJCF camera semantics.
  The native camera and simulation stream can still collect RGB, optical
  depth, world normals, part identifiers, contacts and joint trajectories.
  Do not use successful import alone as evidence of dynamics parity.

## Verification

`python scripts/compare_mjcf.py /path/to/emb result.json --cuda` uses
MuJoCo 3.3.1 as an offline oracle. It compares the gantry and a separate
included pendulum under custom gravity. It checks XML vs JSON identity,
CPU trajectories versus the oracle, three CPU and three CUDA lanes, and
a scene edit. Both examples are collision-free. The desktop audit covers
attachment-only loading and interactive edits. These checks are scoped to
the stated models. They are not a general MJCF conformance test.
