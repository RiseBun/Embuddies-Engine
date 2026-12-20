# Elliptic contacts and collision masks

The standalone CPU and CUDA kernels support MJCF pyramidal and elliptic
friction for condim 3, and normal-only contact for condim 1. For a pair,
the greater contact dimension wins. The default remains pyramidal in MJCF.
For native JSON set the top-level fields as follows.

```json
{
  "contact_response": {"time_constant":0.02,"damping_ratio":1,"cone":"elliptic"},
  "impratio":1
}
```

The elliptic solver minimizes the regularized impulse objective in a
normal and two orthogonal tangent directions. The dual projection enforces
a nonnegative normal impulse and a tangent norm bounded by the normal
impulse times the sliding coefficient. It uses the greater material
coefficient. Tangential regularization equals normal regularization divided
by impratio. The native implementation uses an accelerated projected
iteration with restart, a per-island step bound, and up to 1024 sweeps.
High-accuracy multi-point cases can cost more than the pyramid path.
The contact target uses pre-kick linear and angular velocities, including
for rotating asymmetric bodies. Each RK stage has its own pre-kick state.

## Filtering

Set contype and conaffinity on each native part or MJCF geom. The pair
is eligible if either type shares a bit with the other affinity, subject
to body and topology exclusions. Defaults are 1. Zeroing both suppresses
ordinary collision while retaining geometry and inertia. The MJCF compiler
also accepts up to 32 body exclusion pairs and converts them into shared
exclusion_mask bits on the affected parts. Copying a part copies its mask.
Reimport after changing body membership to recompute those bits.

Repeated worldbody sections are processed in order. Repeated option
sections retain earlier integrator and cone settings unless overridden.
Flag contact=disable and gravity=disable are compiled into collision masks
and the gravity vector. Energy output and multiCCD settings emit warnings
when requested. They do not activate MuJoCo algorithms. Explicit pair
overrides, priorities, condim 4/6, torsion and rolling-friction rows,
per-geom solref/solimp and exact general mesh manifolds remain unsupported.
The device body record changed from 43 to 47 words. Rebuild host and PTX
together and regenerate raw device snapshots from earlier builds.

## Verification

From the preview folder run the supplied diagonal-load fixture without any
external simulator.

```powershell
./Embuddies.exe studio elliptic.xml --actions elliptic-actions.json --stride 1 --open
./Embuddies.exe batch elliptic.xml elliptic-actions.json --worlds 3 --stride 1 --cuda-physics 0
```

From source the following checks require an offline Python environment with
MuJoCo 3.3.1 and NumPy. Omit --cuda for CPU-only verification.

```text
python scripts/compare_elliptic.py PATH_TO_EXE elliptic.json --cuda
python scripts/compare_filters.py PATH_TO_EXE filters.json --cuda
```

The first audit compares 400 steps per sphere and box fixture including
instantaneous resultant contact force, state drift, matched-state replays,
and three CUDA lanes. The second checks nine filtering and friction cases
over 160 steps. The examples cover a flat support surface. They do not
establish accuracy for arbitrary mechanisms or certify real-world use.
