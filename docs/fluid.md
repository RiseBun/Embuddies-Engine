# Wind, inertia-box drag and scalar drives

Open examples/wind.xml in Studio. In the Windows preview, Open-Wind.cmd
plays a two-axis mechanism with a tilted foil. Input slots follow the
native joint order. No reference simulator is required to run it.

## Fluid settings

The MJCF option attributes density (kg/m³), viscosity (Pa s) and wind
(world-frame m/s) map to the native scene object below. Omitted fields
default to zero. A wind vector alone exerts no force in vacuum.

```json
{"fluid":{"density":1.225,"viscosity":0.018,"wind":[3,-1,2]}}
```

Each moving body uses its mass and principal inertia to compute an
equivalent box. Linear and angular resistance include viscous and quadratic
terms. Implicit integration includes velocity derivatives. CPU and CUDA
contact batches consume the same section records. The joint-only GPU path
rejects fluid models. Aerodynamic ellipsoid forces, lift coefficients,
buoyancy, wake interactions and spatially varying winds are outside this
model. MJCF fluidshape is rejected.

Fixed child transforms are flattened for dynamics. With fluid enabled
at import, welded assemblies retain per-body mass, center and inertia in
fluid_sections. Net torque includes the moment arm of each section force.
These assemblies lock mass-changing edits. Reimport the source MJCF after
editing physical dimensions or enabling fluid on a previously dry assembly.
Native free-body angular velocity uses world coordinates. Convert MuJoCo
local angular velocity through the current orientation before comparison.

## Joint springs and actuators

Scalar hinge springref follows compiler angle units. Slider springref is in
meters. Native spring references are radians or meters. Nonzero stiffness
compiles to a one-axis fixed elastic path after user tendons, sharing the
256-path limit. Position dampratio uses the home configuration's diagonal
mass and joint-space stiffness. Specify either kv or dampratio.
Joint general actuators support stateless fixed gain and zero-offset affine
restoring and damping bias. No activation dynamics or variable gains.
The jacobian attribute is validated. Native matrix storage is selected
independently.

## Reproduction

Use an offline MuJoCo 3.3.1 checkout for the original XMLs and the Python
package of the same version with NumPy for numerical comparisons.

```text
python scripts/compare_fluid.py EXE fluid.json --cuda
python scripts/compare_welded_fluid.py EXE CHECKOUT welded.json --cuda
python scripts/compare_tendon_upstream.py EXE CHECKOUT drives.json --cuda
```

The flow suite uses eight 700-step trajectories over four integrators.
The welded test runs the unmodified tumbling thin object for 500 steps
before impact, compares all poses and velocities, and checks native format
replay. The drive suite exercises four tendon and spring cases plus two
actuator fixtures. The symmetry test isolates wind with zero gravity.
Under gravity the velocity-dependent effective mass changes the response
even after subtracting the still-air baseline.
