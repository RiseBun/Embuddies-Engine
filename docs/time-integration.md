# Native time integration and CPU workers

Select a mode with MJCF `<option integrator="RK4"/>` or the native JSON
field `"integrator": "RK4"`. Existing scenes default to Euler. Rust callers
can set `Model::with_integrator`. Unknown modes fail at import.

| Mode | Velocity update |
|---|---|
| Euler | Semi-implicit position update. MJCF passive damping is implicit and actuator feedback is explicit. |
| implicitfast | Adds the unsaturated actuator velocity derivative to the articulated mass diagonal. |
| implicit | Includes the derivative of recursive velocity bias. Uses the projected mass matrix and pivoted LU. Free bodies include the gyroscopic derivative. |
| RK4 | Evaluates four stages at fixed control, solving drives and contact at each stage. Integrates free orientations in local tangent coordinates. |

The implicit solver polarizes the quadratic velocity bias with gravity removed.
It uses a bounded dense scratch matrix for the nonsymmetric solve. The fast
solver retains the packed tree factor. Imported models use Euler-style
free-body rotation except for RK4, which updates orientations using the
weighted local angular velocities. Native JSON retains its separate
rotation_integrator setting for Euler and implicitfast.

CPU and PTX share the stage and derivative code. A stage is internal to a tick.
Sampling, command consumption and playback advance once per completed tick.
RK4 exports the last stage's contact sample, not an integrated force estimate.
It uses discrete stage contacts without the rigid Euler path's swept impact
subdivisions. Fast impacts and hard limits can be missed. Use smaller timesteps
and verify contact behavior for the intended task. Unsupported MJCF actuator
dynamics, torsional and rolling friction and floating-base joint trees remain outside
the comparison. The MuJoCo runtime is only used in the separate test harness.

## Examples

From the Windows preview folder run

```powershell
./Embuddies.exe batch instrumented-rk4.xml gantry-actions.json --worlds 8 --workers 4 --stride 10 > cpu.jsonl
./Embuddies.exe batch instrumented-rk4.xml gantry-actions.json --worlds 8 --cuda-physics 0 --stride 10 > cuda.jsonl
```

Workers own disjoint world ranges for the run. Output is emitted in original
lane order with one bounded channel per worker. The default CPU concurrency
is capped by available parallelism, 64, and the world count. Request 1 to
64 workers on CPU only. The header records the actual cpu_workers count
and reports zero on CUDA.

## Reproduce from source

```text
python scripts/compare_integrators.py PATH_TO_EXE comparison.json --cuda
python scripts/compare_integration_drop.py PATH_TO_EXE drop.json --cuda
```

With MuJoCo 3.3.1 and NumPy, the first check compares 800 time steps of
a driven articulated assembly and free flight, then the angular motion of
a spinning asymmetric body. Seven distinct input streams exercise three
workers against serial and device runs. The second checks 600 steps of a
sphere dropping onto a static box. These fixtures do not establish accuracy
for arbitrary mechanisms, contact manifolds or controllers.
