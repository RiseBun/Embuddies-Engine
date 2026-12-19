# Native Rust CUDA joint dynamics

The optional kernel shares equations.rs with the CPU. Each CUDA thread advances
one fixed-base tree in FP64 including gravity, Coriolis forces, joint limits,
armature, damping, bounded PD plus feedforward, and unit-ratio coupling. Each
world may have different parameters but the same joint count and timestep.
Supported inputs are 1–12 joints, standard gravity and hinge limits within
±64 rad. The joint kernel excludes contacts. See Contact dynamics below for the second kernel.

## Build

Install the Rust target in the toolchain used by maturin. On Linux:

```sh
rustup target add nvptx64-nvidia-cuda
EMB_CUDA_BUILD=1 maturin build --release --locked
```

On Windows PowerShell:

```powershell
rustup target add nvptx64-nvidia-cuda
$env:EMB_CUDA_BUILD="1"
maturin build --release --locked
```

Without the environment flag the build remains CPU-only and calling cuda()
fails explicitly. No CUDA SDK, MuJoCo, Warp or third-party physics runtime
is needed. The optional build invokes rustc for the device crate with the
experimental PTX kernel ABI and inline assembly, enabling RUSTC_BOOTSTRAP only
for emb_device in that child process. Tested with Rust 1.88 Linux and 1.95
Windows. The prebuilt core's bounds panic symbols are resolved to device
traps. Unknown external symbols abort compilation. A driver trap is fatal to
that GPU context. Restart the process if the driver reports a context fault.

The wheel embeds PTX for sm_75 and newer NVIDIA hardware. At runtime the
driver JIT compiles the module. The binding retains the GPU primary context
and pushes/pops it around each driver operation. All device pointers remain
private to Rust. Model, current, candidate and command storage persist across
steps. Only finite candidates are committed after synchronous readback.
Inputs and outputs cross the host boundary each control interval. This is
not zero-copy PyTorch integration. There is no silent CPU fallback.

## Training and checks

Install the built wheel in the training environment and run outside the source
tree. cuda_compiled reports build capability. A successful audit also checks
the installed driver and executes the kernel. Optionally set EMB_PANDA_XML
to include a nine-joint arm with coupled fingers.

```sh
python -m embuddies doctor
python -m embuddies.cuda_audit cuda-audit.json
python -m embuddies train runs/ppo --cuda-physics --worlds 1024 --mode ppo --updates 10
python -m embuddies train runs/bc --cuda-physics --worlds 1024 --mode bc --updates 10
python /path/to/scripts/verify_native_cuda.py
```

The trainer limits batches to 4096. The lower-level interface supports
16384 worlds and 1–512 steps per call. Use smaller horizons on display GPUs.
The report distinguishes physics_device (driver device) from device (policy
and optimizer). Add --contacts to include environmental contacts. Studio
uses CPU simulation to replay the resulting policy.

```python
from embuddies.dynamics import Articulations, mechanism
from embuddies.robot import chain

model = mechanism(chain(3))[1]
batch = Articulations([model], 1).cuda(indices=[0]*1024)
observations = batch.step([[0.2, -0.1, 0.3]]*1024, 10)
```

cuda() starts at the specified models' home states. Optional indices select
and replicate templates. step accepts optional efforts with the same shape.
step_bytes accepts contiguous little-endian float64 [world, 2, joint] bytes
(target, effort) and returns the same shape (position, velocity).

The audit uses 50 ten-tick intervals with seeded varying targets and efforts.
For throughput it reports median world-steps per second over three warmed
trials of eight ten-tick intervals, including dispatch and host round trips.
Compare cpu4 and cuda for identical list APIs. cuda_packed is a separate
measurement with prepacked inputs and binary output. Timings exclude model
creation, JIT, policy inference and rendering. Small batches can favor the CPU.

## Contact dynamics

The second PTX entry advances free bodies together with driven links. The CPU
and GPU share the box SAT, face clipping, sphere tests, articulated effective
mass, normal impulse, Coulomb friction disk and 24-sweep iterative solve.
A scene can set contact_response stiffness and damping. Each thread owns one
world. Static or moving boxes and spheres may be combined on one free body.
The API reports final-tick impulses on body B in world coordinates.

```python
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import fixture

sim = ContactWorld(fixture(.8), count=128, cuda=True)
sim.step([[0, .019, .019]]*128, 200)
saved = sim.snapshot()
for i in range(1, 51):
    state = sim.step([[.002*i, .019, .019], [0,0,0]]*64, 10)
print(state[0]["bodies"]["payload"]["pos"], state[1]["bodies"]["payload"]["pos"])
sim.restore(saved)
```

Run `python -m embuddies.cuda_contact_audit contacts.json` to check paired
grasp/release, zero friction, compliant drops, replay, and transactional overflow.
Run `python -m embuddies train runs/contact --cuda-physics --contacts --worlds 64 --updates 2`
for tracking. Supply --train and --test-xml with Engine JSON paths for custom
scenes. The tracking reward measures joint error, not grasp success.

Limits per world are 0–12 joints, 32 sphere/box colliders and 32 concurrent
contact points. One template per batch, 1–4096 worlds and 1–512 ticks per
call. Invalid actions, overflow or nonfinite output abort the entire step.
Use the CPU backend for hulls, meshes and cylinders. For cylindrical parts,
Studio's CUDA contact training explicitly uses box proxies and records them
in contact-scene.json and report.json. The authored scene and CPU playback
retain their original collision representation. The Python API requires
cylinder_proxy="box" in the scene to request the same approximation.
