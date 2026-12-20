# Native measurement streams

Load instrumented.xml in Studio or run these commands from a preview directory.

```powershell
./Embuddies.exe studio instrumented.xml --actions gantry-actions.json --stride 10 --open
./Embuddies.exe simulate instrumented.xml gantry-actions.json --stride 10 --frames capture --studio
./Embuddies.exe batch instrumented.xml gantry-actions.json --worlds 3 --stride 10
```

Each simulation row contains a `sensors` object. Scalar readings are one-element arrays.
The first simulation row is the initial state. Subsequent rows are sampled at the reported
tick after integration. Use the tick to pair states.jsonl with the exported camera stream.
Batch output has readings for each lane under `states`. CUDA advances the physics,
then the host evaluates sensors on downloaded states at output cadence.
Studio recomputes the same stream when seeking backwards.

## MJCF and native scenes

Use unique names in the MJCF sensor block. Clock reports simulated seconds.
Jointpos and jointvel address scalar hinge and slide coordinates.
Tendonpos and tendonvel measure [tendon](tendons.md) length and speed.
Gyro, velocimeter, magnetometer and rangefinder address a named site.
The first three express angular velocity, point velocity and the option magnetic field
in site axes. Rangefinder casts along site +Z, skipping the attached owner.
It measures native collision geometry and returns -1 for a miss. Collision proxies,
merged fixed links, transparency and rays originating inside solids may differ from
MuJoCo visual geometry.

Framepos, framequat, framexaxis, frameyaxis, framezaxis, framelinvel and frameangvel
accept named site, geom or xbody frames and optional reftype plus refname.
Xbody refers to the body origin. Inertial body frames are unsupported.
Velocity relative to a moving frame removes reference point motion and the
angular transport term before rotating into reference coordinates.
Quaternions use w,x,y,z order. Nonzero cutoff clips scalar and vector measurements
except orientation and unit axes. No noise, accelerometer or force/torque model
is provided by this bank.

Conversion stores used mounts in `sensor_frames` with a local position and quaternion.
Owner is a compiled link or free body id, or null for world. These mounts follow motion.
When editing geometry placement in JSON, update its associated mount as well.
For example, add the following fields to a native scene with a link named rail.

```json
{
  "sensor_frames": {"tip":{"owner":"rail","pos":[0,0,0.1],"quat":[1,0,0,0]}},
  "sensors": [{"name":"tool","type":"framepos","frame":"tip"},
              {"name":"speed","type":"jointvel","joint":"rail"}]
}
```

## Offline verification

Run `python scripts/compare_sensors.py PATH_TO_EXE report.json --cuda` with NumPy and
MuJoCo 3.3.1 in the test environment only. The oracle uses mj_forward after each step
to refresh derived quantities at matching timestamps. The fixture exercises 18 channels
for 1000 steps with a moving reference, offset pivot, three drive types and a floor ray.
This is a kinematic measurement check on one mechanism, not a contact accuracy bound.
