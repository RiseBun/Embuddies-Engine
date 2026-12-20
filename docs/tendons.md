# Tendon transmission

Open tendons.xml in Studio or launch the Windows preview with the supplied
actions. The example contains an independent hinge and slider, a fixed
differential and a site path with two pulley branches.

```powershell
./Embuddies.exe studio tendons.xml --actions tendons-actions.json --stride 1 --open
./Embuddies.exe mjcf tendons.xml converted.json
./Embuddies.exe batch tendons.xml tendons-actions.json --worlds 3 --cuda-physics 0
```

The native scene stores a list named tendons. A fixed path has a coefficients
array of joint and coef objects. A spatial path has a segments array with
mount keys a and b and a positive divisor. These keys refer to sensor_frames.
A pulley starts a new branch. Only segments in that branch use its divisor.
The coordinates are compiled joint-pivot coordinates. A mount with a null
owner is fixed in world space. A tendon site on a free root is unsupported.

The Studio tendon panel edits stiffness and damping through validated scene
transactions. A depth-tested gold line shows each spatial segment. This is
a display overlay only. It adds no collision geometry or sensor pixels.
Fixed tendons express linear combinations of coordinates, so there is no
unique physical route to display. The same edit can be supplied to emb edit.

```json
{"ops":[{"op":"tendon","name":"cable","value":{"stiffness":12,"damping":1.25}}]}
```

## Physics

Length and its Jacobian are computed at each dynamics stage. The solver
maps scalar actuator, spring and damper forces into generalized coordinates.
A two-value springlength defines a dead band for the spring only. Omission
uses the home configuration, recomputed on compilation. Damping always
opposes cable speed. Armature adds a projected inertia and, for spatial
paths, the velocity bias from endpoint acceleration and direction change.
The matrix follows MuJoCo 3.3.1's ancestor sparsity. The force projection
can still span separate branches. Implicit modes include the cable damping
derivative. The contact solver uses the same modified inertia when applying
the implicit velocity correction.

A motor, position servo or velocity servo may address a tendon. MJCF
import reserves one unused scalar joint control slot per tendon drive, in
axis order, after excluding axes with joint actuators. Look up drive.slot
in converted.json and use the native joint order in the stream header.
The slot is a command channel and does not also apply direct joint torque.
Supply zero for any remaining unactuated axis. The control vector is not
guaranteed to have MuJoCo actuator order. Gear, feedback gains, control
bounds and symmetric force bounds are supported. Multiple drives on a
tendon and asymmetric force bounds are rejected.

The native Rust Model builder accepts up to 256 tendons and 256 straight or [guided](wrap.md)
segments per spatial path. Use the contact batch for CUDA. The joint-only
device API rejects tendon models. Native CPU and CUDA contact solvers read
the same immutable path records. Sensor names tendonpos and tendonvel
report length and speed via the usual named sensor dictionary.

Not covered yet are arbitrary mesh wrapping, dry friction, path length
limits, tendon equalities, muscular activation dynamics, and free-root
attachments. Spring compression is permitted by the spring law. Use an
appropriate dead band for a slack cable.

## Verification

From the source checkout, with NumPy and MuJoCo 3.3.1 in the offline test
environment, run the following. Remove --cuda for CPU-only verification.

```text
python scripts/compare_tendons.py PATH_TO_EXE results.json --cuda
python scripts/compare_tendon_upstream.py PATH_TO_EXE MUJOCO_SOURCE upstream.json --cuda
```

Eight 700-step runs exercise separate branches and a serial chain under
four integrators, comparing positions, velocities, tendon sensors and
three batch lanes. The upstream check uses the unmodified springlength
and spatial armature fixtures for 1000 steps each. These checks do not
establish arbitrary contact or whole-model compatibility.
