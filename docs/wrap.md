# Guided spatial tendons

Use the bundled example to inspect a cable pulling two sliders over a drum.
In the preview directory run Open-Wrap.cmd or the following commands.

```text
Embuddies.exe studio wrap.xml --actions tendons-actions.json --stride 1 --open
Embuddies.exe batch wrap.xml tendons-actions.json --worlds 3 --workers 3
Embuddies.exe batch wrap.xml tendons-actions.json --worlds 3 --cuda-physics 0
```

Insert one named sphere or cylinder between two sites in a spatial tendon.
The optional sidesite selects a route. An interior sidesite uses the inverse
wrap rule. Without a sidesite the shorter unobstructed route is preferred.
For a cylinder the radius is exact and its axis extends indefinitely.
An endpoint inside the projected disk falls back to a straight segment.
See [tendons](tendons.md) for spring, drive, sensor and pulley semantics.

```xml
<spatial name="drive" stiffness="12" damping=".35" springlength=".54">
  <site site="a"/>
  <geom geom="roller" sidesite="side"/>
  <site site="b"/>
</spatial>
```

The compiled segment stores wrap and optional side frame keys. The guide
frame in sensor_frames carries its radius, type, local position, rotation
and parent. To change a guide's dimensions edit the source MJCF and import
again. A visual-only geometry edit does not resize the guide frame.
Both native CPU and CUDA solvers compute tangent points at each dynamics
evaluation. Forces act on the endpoints and on moving guide bodies. The
Studio overlay samples the analytic arc. This line is excluded from
training sensor images and does not generate contacts.

Current limits include one guide between consecutive sites, scalar joint
trees and zero tendon armature for guided paths. The pinned upstream
mj_tendonDot also rejects the derivative for this combination. Joint
armature remains available. Routing assumes a massless ideal cable and
does not model winding history, capstan friction or deformable rope.

## Offline numerical check

```text
python scripts/compare_wrap.py PATH_TO_EXE wrap-report.json --cuda
```

Use NumPy and MuJoCo 3.3.1 for this development check only. Omit --cuda
for CPU validation. Eight 700-step trajectories compare joint coordinates,
velocities and named length and velocity sensors at every step, including
initial state. Three replicated lanes check consistency. Cases include
lift-off, mobile and fixed guides, implicit side selection, long arc,
inverse wrapping and a second pulley branch. XML and imported JSON must
produce identical serial records. The test rejects four malformed or
unsupported routes. These tests cover selected paths, not all degeneracies.
