# Native mesh assets

Open channel.xml in Studio or use Open-Channel.cmd in the preview bundle.
The concave fork uses a closed triangle surface. The inner block is a second
hinged body. Contact is disabled in this two-axis inertia example. Toggle
collision view to compare the proxy with the original faces.

## MJCF

Specify a mesh name with vertex triples and optional zero-based face triples,
or use a local OBJ or STL file. Without faces the compiler constructs the
convex hull of the point cloud. Explicit triangles must currently form a
closed consistently wound solid, including in shell mode. Input resources
remain subject to scene budgets and the normal relative-path checks.

```xml
<asset>
  <mesh name="wedge" vertex="0 0 0  1 0 0  0 1 0  0 0 1"
        scale=".2 .1 .05" inertia="exact"/>
</asset>
```

Subtract refpos, rotate by the inverse normalized refquat, then apply
per-axis scale. A reflected inline exact mesh needs winding consistent
with its transformed vertices. File import adjusts winding automatically.
Geometry position and rotation apply after asset transforms. The native
part stores vertices and faces directly in the transformed asset frame.
The independent mesh_inertia field keeps the following modes through edits.

| Mode | Measure for mass and inertia |
| --- | --- |
| exact | Signed tetrahedra inside a closed solid |
| convex | Solid convex hull |
| shell | Triangle surface, density in mass per area |
| legacy (MJCF default) | Absolute pyramid volumes about the face centroid, then about the computed center |

An explicit geom mass rescales the inertia. Native meshes without an
explicit mesh_inertia continue to use signed solid integration.
MJCF mesh contact uses a convex hull in all modes. For concave contact
use separately authored collision cells. A camera-visible opening does
not imply the collision proxy has the same opening.

## Capture

Studio derives the triangle surface directly from each imported part.
A user-supplied visual with replaces takes precedence. Picking the
derived surface selects the source part. For dataset export use
`simulate channel.xml tendons-actions.json --frames NEW_DIR --visual`.
Read camera.json camera_labels for the pixel ID mapping. The derived
label adds @surface, repeated if needed for uniqueness. Collision-only
capture omits --visual. Material textures and authored normals are not
imported. Shape and collision identity are independent of mass mode.

## Validation

```text
python scripts/compare_mesh_inertia.py EXE result.json --cuda
python scripts/compare_mesh_contacts.py EXE MUJOCO_331_CHECKOUT contacts.json
python scripts/audit_mesh_camera.py EXE --cuda
```

The first two development checks use MuJoCo 3.3.1 as an offline oracle.
Seven 700-step runs check mass, center, tensor, positions, velocities,
sensors, serial vs three lanes, and native JSON replay. The second script
measures trajectory deviations over 500 steps on four untouched upstream
contact fixtures. It requires aligned initial poses and finite states,
and reports deviations without imposing a parity threshold. The camera
audit checks the visible mesh and hidden hull IDs on three captured frames.
