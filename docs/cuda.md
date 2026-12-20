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
and pushes/pops it around each driver operation. Physics state pointers remain private to Rust. Model, current, candidate and command storage persist across
steps. Only finite candidates are committed after synchronous readback.
The ordinary batch APIs copy actions and results through the host.
The resident tracking API below uses a different transport.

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

Limits per world are 0–12 joints, 512 collision cells and 64 simultaneous
contact points. One immutable geometry table serves a ContactWorld batch.
The kernel accepts spheres, oriented boxes, cylinders and closed convex hulls
(up to 512 vertices per hull). Concave assets use the same precomputed
convex cells as CPU. Cylinders use the same 48-sided fallback and analytic
face/sphere cases as CPU. A scene can explicitly request cylinder_proxy="box".
Counts refer to convex cells after decomposition, not the number of objects.
Invalid input or contact overflow aborts the batch. Use 1–4096 worlds and
1–512 ticks per call. Scratch storage is allocated per world as 96 KiB plus 952 bytes (including 248 bytes for integrator stages)
per collision cell. ContactWorld.cuda_scratch_bytes reports the aggregate
arena allocation, excluding models, geometry, states and transfer buffers.
The count and world limits are independent caps. Check device memory before
combining maximum-size scenes with maximum batch sizes.

Starting at 13 cells, CPU and GPU sweep world-space bounds along the axis
with widest center spread. A successor list skips static-static pairs. Bitset
iteration restores ascending pair order for the sequential impulse solver.
Bounds and shape caches are private to one dispatch. Dense overlap can still
be quadratic. The limit on actual contact points is separate from broad-phase
capacity. Contact overflow rejects the entire step without advancing time.

Run scripts/verify_broadphase.py OUTPUT.json on the standalone CUDA wheel
for sparse 32/128/512-cell batches, moving compound gates, snapshot replay
and 64/65 point capacity checks. Timings include host reads and Python
observation decoding. scripts/verify_solids.py also tests the 48-cell bore
on CUDA and CPU.

## Depth-guided manipulation

Set EMB_PANDA_XML to your local Panda model and assets. In native Studio
choose Rust CUDA in the grasp control panel. CPU remains the default. In Python:

```python
from pathlib import Path
import os
from embuddies.pick_audit import scenes
from embuddies.tabletop import batch

cases = list(scenes(Path(os.environ["EMB_PANDA_XML"])))
traces = batch(cases, mode="adaptive", cuda_device=0)
print(sum(t["success"] for t in traces))
```

The Rust CPU camera initializes targets from depth. Each trial has its own
inverse-kinematics and grip controller. Rust CUDA advances ten physics ticks
per command, including finger reactions. The CPU controller updates the next
command using the returned joint state and pad impulses. No precomputed
trajectory or payload pose enters feedback. The scorer separately checks
bilateral contact, clearance from the table and lift above 70 mm over the
last five samples. Trials that fail localization or finish early stop stepping.

Use 1–256 trials with matching joint count, cell count and timestep. Shape,
mass, initial pose, link parameters and grip mode can differ. A CUDA failure
is reported without CPU fallback. The installed native wheel can run
`python -m embuddies.cuda_pick_audit pick.json` to compare 30 seeded scenes
and two negative controls against Rust CPU. Timing includes scene setup,
depth acquisition, controllers and host transfers. The GPU solver prioritizes
parity; complex contacts can be substantially slower than CPU. HDF5 export
still requires strict CPU replay and may reject divergent CUDA trajectories.

## GPU-resident policy exchange

When both policy and physics run on CUDA, the PPO and BC trainer uses
TensorReach. Add --host-exchange for the prior NumPy path. A CPU policy
still uses host exchange. See report.json for exchange, training_buffers
and the physical GPU name. Studio displays the selected exchange mode.
EMB_CUDA_PYTHON may name an absolute path to a separate interpreter with
CUDA Torch and NumPy compatible with the native wheel. Only Studio CUDA
training subprocesses use this override. The interpreter must be trusted.

```python
from embuddies.tensor_reach import TensorReach
import torch

env = TensorReach([scene_path] * 256, contacts=True)
try:
    goal = torch.zeros(256, len(env.q), device=env.device)
    obs = env.reset(goal)
    obs, reward, success = env.step(torch.zeros_like(goal))
    obs = env.reset(-goal, mask=success)
    print(env.stats())
finally:
    env.close()
```

Use normalized floating actions and targets in [-1, 1]. One action is a PD
target held for 10 physical steps by default. Observation order is normalized
position, scaled velocity, normalized goal. The reward is the negative mean
of squared position error plus 0.02 times squared scaled velocity. Success
requires every absolute normalized joint error to be less than 0.1.
The trainer uses fixed horizons. Masked reset is for explicit control of
individual episodes. Shared-contact scenes require identical topology and
parameters. Without contacts, compatible arms can have different dynamics.

Two Rust-owned FP32 exchange arrays are exposed via the CUDA Array Interface.
Torch must alias them on import. Private FP64 state, model, geometry, contact
scratch, candidate and committed goals are separate. Rust receives no
application-supplied device pointer. The adapter stages actions in device
memory and clones results on the device to preserve prior observations.
It synchronizes the current Torch producer stream before launching the
driver kernels. Each reset or action returns one four-byte status word
to the host before swapping the private state banks. A rejected batch
cannot partially advance. This path is synchronous and includes device-side
copies. Reset targets supplied from NumPy, metrics, checkpoints and the
optimizer are outside this per-step transfer count. The CUDA camera and
image export still have their own host staging path.

Run `python scripts/verify_resident.py audit.json` with CUDA Torch. The paired
environments receive the same CUDA actions. Rates count world control
intervals per second with 10 substeps each. The audit alternates the order
of the two methods, excludes reset and one warm-up, checks the final state
and reward of each block and uses five timed blocks. It checks partial
resets, changing streams, invalid input rollback and observation lifetimes.
`python scripts/verify_resident_training.py learning.json` checks PPO and
contact BC on synthetic tracking tasks, including checkpoint reload.
Wall time includes startup. These are smoke tests, not transfer claims.

See [adaptive reach training](curriculum.md) for Rust goal and drive randomization.
