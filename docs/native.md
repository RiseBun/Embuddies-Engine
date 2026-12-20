# Rust runtime and RGB-D data

The default Python build contains Rust dynamics, scene transactions, geometry
sweeps, branching and the CPU sensor. It does not compile the MuJoCo bridge.
The native wheel supports [Studio](../STUDIO.md) via the studio extra. The reference build adds the MJCF bridge for
legacy Panda tasks, collection and verification. Both wheels use the same package
name and version. Install only one per environment. Run installed commands
outside the source tree to avoid loading a stale local extension.

## Install from source

Use Rust and Python 3.10 or newer. From the repository root choose one build.

```sh
# Native
python -m pip install ".[learning,studio]"
# OR reference and Studio
python -m pip install "mujoco==3.3.1" "maturin>=1.8,<2"
python -m pip install --no-build-isolation --config-settings="build-args=--features reference" ".[learning,studio]"
```

Python extras alone cannot turn on a Rust feature. For offline builds use
`maturin build --release --locked` and optionally `--features reference`.
The complete Cargo workspace includes the benchmark implementation and needs
MuJoCo headers. To check only native targets use
`cargo check --locked -p emb-python` and `cargo test --locked -p emb-dynamics`.
From outside the checkout, run `python /path/to/scripts/verify_native.py`
against the native-only installation. It blocks the MuJoCo module and runs
the world, sensor and recorder suite plus a short PPO test.

## Use

```sh
emb-engine doctor
emb-studio --runtime rust --root runs/native --port 8098  # separate terminal
emb-engine native-demo sample
emb-engine record sample/scene.json sample/actions.json episode.h5 --stride 10
emb-engine train training --contacts --worlds 8 --updates 10
```

The demo has a four-axis planar arm and a loose block. It writes 40 frames at
320 × 240 and a final RGB preview. The record command uses 160 × 120 by default.
Its actions file is a JSON array of control vectors in scene drive order.
Output creation uses a same-directory hard link and refuses to overwrite data.
Use a filesystem with hard-link support. The native contact training option
accepts one training and one evaluation JSON. See [limits](dynamics.md).

```python
from embuddies import World

world = World.load("sample/scene.json")  # JSON selects Rust, XML selects reference
try:
    s = world.snapshot()
    paths = [[[i/16]*len(world.joints)]*100 for i in range(8)]
    futures = world.branch(s, count=8).rollout(paths, steps=100)
    obs = world.step(paths[1][0])
    frame = world.render(320, 240)
    world.restore(s)  # invalidates actions with the old epoch
finally:
    world.close()
```

## Sensor convention

A frame uses current collision geometry. RGB uses opaque diffuse colors,
a directional light and hard shadows. It is a synthetic sensor, without
textures, transparency, optical distortion or rolling shutter. Cylinders use analytic rays. Mesh sensors and contacts share Rust convex cells with one authored ID per part. Explicit legacy convex_hull records still fill cavities. No graphics device or display is required.
The axes are three world-space vectors (right, down, forward). Intrinsics are
fx, fy, cx, cy in pixels, pixel centers use integer coordinates. Default
vertical field of view is 45 degrees. Depth is optical Z in metres. Background
has zero depth, zero normal and ID 0. Part IDs are one-based indices into the
labels attribute. Normals are world-space unit vectors.

HDF5 schema `embuddies.native.v1` stores the original scene bytes and SHA-256,
camera calibration, body order and stride. Each row is the state **after**
holding action for stride steps. Contact force is the mean over the final
physics substep only. Joint positions precede each free body's xyz and wxyz.
Joint velocities precede world linear and angular velocities. For full-rate
contact histories use stride 1. No sensor noise or real-world calibration is
implied by these samples.

[Native Panda arm import and verification](dynamics.md#native-arms-and-the-panda-benchmark)

## Convex bevel modifier

Open a part's recipe in native Studio, set the local radius in millimetres
and the subdivision count, add the modifier, then build. Reapplying to a
bevel updates the outer modifier. The source remains editable in JSON.
For standalone use run `emb mesh examples/bevel.json part.obj`.
Recipes use metres before the outer part transform. Nonuniform outer scale
stretches the roundover. One segment gives a chamfer, 2–8 sample a rolling
ball on the inset solid. Near-parallel normals share a coarse arc.
Use closed convex operands with <=64 support planes and <=512 output
vertices. Reduce segments or tessellation when over budget. Apply the
modifier before cutting bores. Concave sources and collapsed cores fail
without replacing the Studio revision. The faceted surface supplies mass,
inertia and collision geometry.

Run `python scripts/verify_bevel.py bevel-output` with CUDA on the native
wheel. Then run `python scripts/compare_bevel.py bevel-output` with the
reference wheel to compare final probe heights on those saved scenes.

## Native camera v3

Use the quality toggle in Rust Studio to preview and record with 16 shadow
samples. The device selector separately chooses CPU or CUDA. From Python,
use `render(shading="studio", shadow_samples=16)`. Budgets of 10–16 split
light samples between five subpixel rays and filter the resolved RGB on the
host, respecting normals, depth and part boundaries. Lower budgets trace one
primary ray. The phase is deterministic and independent of replay row.
Convex hull lighting interpolates angle-weighted normals within a 35 degree
crease threshold. Visual skins use their existing mesh normals.
Segmentation, metric depth and sensor normals always describe the pixel
center. RGB may mix foreground and background at silhouettes. Use sensor
shading for unfiltered RGB. New recordings identify the renderer as
`emb-camera-v3`. Use the original renderer to reproduce v2 studio colors.
Run `python scripts/verify_lighting.py output` with a CUDA-enabled build.

## Interactive native viewport

The Rust runtime serves neither Three.js nor the legacy WebGL viewport.
Click an object to inspect the camera label and optical depth. The pick ray
uses the current timeline frame and the same projection and visibility as
the displayed image. Imported skins can have display-only labels.

At the initial frame choose XY, X, Y, Z or screen-plane motion for a root
fixed/free body. Drag from the object and release to validate the proposed
pose. Hold Shift for 10 mm increments or Alt for camera orbit. A move
changes the body origin without modifying part materials or offsets.
The temporary world is discarded after rendering. Save to publish a new
revision, or Escape to discard. Linked bodies retain their joint controls.
Previewing a moved body renders its proposed initial state, not a future
trajectory. Reference Studio retains its WebGL controls.

Optional browser test: install Playwright in a test environment and run
`python scripts/verify_viewport.py output` with Edge on Windows or Playwright
Chromium on Linux. Uses a temporary scene and an ephemeral loopback port.

## Rust PPO

Select **PPO · Rust CPU** in native Studio or use a fresh output directory:

```sh
python -m embuddies train run-01 --mode rust_ppo --contacts --worlds 16 --updates 240
python -m embuddies train run-02 --mode rust_ppo --independent --curriculum --train a.json b.json --test-xml heldout.json
```

Python and NumPy bridge Engine JSON, goals, environment batches and files.
Rust implements the two tanh MLPs (64,64), Gaussian policy sampling, rollout
storage, fixed-horizon GAE (32 steps, gamma .97, lambda .95), clipped
surrogate (.2), critic loss, global gradient clipping (.5) and Adam. Four
shuffled epochs are used per update. No Torch import is needed on the CLI
or in native Studio for this mode. The default actor and optimizer run on CPU.
Add `--cuda-physics` to use GPU simulation with host exchange. For resident
GPU optimization choose the existing Torch backend. This task tracks joint
positions even when contacts are enabled. Success requires every normalized
joint error below .1 throughout the final five control steps.

The portable inference file `policy.emb` stores an EMBPPO01 header, one
joint count byte and little-endian f64 rows (bias last). It does not resume
an interrupted optimizer. Studio checks the actor digest before replay.
Inputs are normalized position, scaled velocity and target vectors in joint
order. Outputs are normalized tanh actions. Keep report.json with the actor.
Run `python scripts/verify_rust_ppo.py results --cuda` on a native wheel.
The separate `scripts/compare_ppo.py` needs PyTorch only for independent
gradient and optimizer comparisons.

### Rust tracking loop

The Rust PPO path runs a whole horizon with the GIL released. The same
emb-agent tracking task drives CPU and CUDA batches with or without contacts.
Python still sets up scenes, resets worlds, samples targets, handles curriculum
boundaries and persists results. With the default CPU actor, CUDA simulation
transfers commands and joint state each control step. Select the CUDA actor
for transfers at rollout boundaries.
The loop consumes only joint coordinates and velocities. Its five-step hold
metric tests joint tracking, not object acquisition or collision avoidance.

On a failed step, reset the simulator before retrying. An empty trainer rolls
back sampled actions and its RNG. An already partial rollout is rejected.
After a CPU contact reset, reacquire the batch because reset replaces it.

Run `python tests/test_tracking.py --cuda` with the installed wheel to compare
the former Python step loop and native rollouts within each backend. It checks
returns, terminal hits, positions, PPO update statistics, actor bytes and
evaluation positions. Timings cover sampling only (eight worlds, 32 control
steps, median of nine paired runs). Omit the flag on CPU-only hosts.

### CUDA contact transport for Rust PPO with CPU inference

In Rust PPO with `--contacts --cuda-physics`, each intermediate step runs
a Rust PTX kernel to validate all packed state values. Each warp owns one
world and returns only its joint positions and velocities in double precision.
Actions still originate on the CPU. The last step downloads the entire batch
for snapshot, visualization and subsequent simulation. Host policy inference,
optimization and the synchronization at each step remain.

The default reserves one extra packed device frame per active batch on first
use. It retains the original device state for rollback until the final reward
and observation are accepted. If the horizon fails, the batch, tick and
sampler are restored together. Reset curriculum bookkeeping separately.
Use `--host-exchange` for the earlier full-download path, which commits each
step independently and needs no extra frame. Joint-only CUDA is unchanged.

`report.json` includes `tracking_transfer` for CUDA contacts. The counters
describe the last successful training horizon only. For H steps, N worlds,
D drives and a full frame of F bytes, state readback changes from H*F to
F+(H-1)*N*D*16. This excludes resets, uploads, driver overhead and evaluation.
Run `python scripts/verify_compact.py measurements.json` with the installed
CUDA wheel for rollback, curriculum training parity, snapshot continuation and
paired latency checks. Compare latency separately from transfer volume.

### Without MuJoCo headers

From the repository root run `cargo native-check` and `cargo native-test`.
These select the standalone crates, including geometry tests, with default
features off. Only the MuJoCo FFI crate is excluded. Native branch and runtime tests run here.
Keep running the full workspace suite for reference builds. To also compile
the optional geometry example with MuJoCo headers available, run
`cargo check --locked -p emb-geometry --features reference --example sculta_mug_mujoco`.

### Online decisions on a native world

```python
from embuddies import World
from embuddies.robot import chain

w = World.load(chain(3))
try:
    prefix = [[0., 0., 0.]] * 10
    tails = [[[k / 10, 0., 0.]] * 70 for k in range(8)]
    with w.predict(prefix, tails, ttl=2.) as decision:
        for _ in prefix:
            obs = decision.step()
        options = decision.results()
        choice = min(options, key=lambda p: abs(p.qpos[0] - .25))
        applied = decision.commit(choice.index)
        assert applied.tick == 11 and choice.tick == 80
finally:
    w.close()
```

The Rust runtime freezes the position commands and starts a CPU predictor.
It advances a private copy through the shared prefix once, then runs up to
64 continuations on up to 16 workers. Results are ordered by input index.
Each includes positions, velocities, terminal tick, number of ticks with
contacts, peak single-contact impulse magnitude (N s) and maximum penetration
(m) across prefix and tail. These are physics diagnostics, not success labels.
Python supplies the task score. Only the first action from the selected tail
is applied to the live world, never its predicted terminal state.

Use one writer. Calling results releases the GIL while waiting. A replacement
decision, ordinary step, pause, restore, close, explicit cancellation or the
monotonic deadline invalidates outstanding work. Expiry does not undo prefix
steps already executed. A decision is bound to one writer, even at identical
ticks. It does not fork external Python RNG, controller or task state.
Use the existing snapshot rollout API for offline replay and joint efforts.
The optional MuJoCo backend retains its own reference worker and Python RUA
adapter. The Studio disclosure rows report actual overlap, which can be zero.

### CUDA actor and critic for Rust PPO

Select a CUDA backend and **PPO · Rust CUDA** in native Studio, or run:

```sh
python -m embuddies train run-gpu --mode rust_ppo --device cuda --cuda-physics --contacts --worlds 16 --updates 240
```

Omit `--contacts` for joint-only simulation. Use `--device cpu` with
`--cuda-physics` for the CPU-policy comparison. Auto retains the CPU actor.
The GPU actor requires the CUDA build, 1–12 actuated joints, and cannot use
`--host-exchange`. The policy file remains EMBPPO01 and replays on CPU.

The explicit CUDA trainer keeps both networks, both Adam moment vectors,
exploration draws, observations, old likelihoods, rewards and PPO scratch
in device memory. GPU threads index the SplitMix stream in pairs and apply
Box-Muller. The Rust host advances its seed by the same number of draws
and uploads four shuffled u32 index arrays. GPU kernels transpose the
active weights, sample the physics trajectory, shift rewards by one control
step, compute GAE and run four epochs of clipped PPO with Adam. The host
submits kernels. CUDA context management uses the driver API directly.

The Python API binds one live training session to a joint or contact batch:

```python
from embuddies._native import CudaPpo

# batch is a CudaBatch or CudaContacts. goals is a flat world-major list.
session = CudaPpo(batch, horizon=32, seed=7)
reward, tail, final, losses, sent, received = session.train(
    center, scale, goals, steps=10, std=.22, lr=.003, isolated=True)
policy = session.checkpoint()  # EMBPPO01 inference artifact
```

Isolated updates start from the current physics frame, leave the batch and
simulation clock unchanged and publish only the trained network state. The
CLI and Studio use this mode for independent episodes. Direct calls default
to advancing the batch and reading the last frame back. A second model bank
protects the previous parameters and moments. Only a finite summary, valid
trajectory and finite model commit the new bank, RNG and Adam step. Releasing
a trainer allows a fresh one on the same batch. Checkpoints export only the
actor, so they cannot resume Adam. Do not share the session across processes.

`tracking_transfer` measures explicit per-update copies after initialization.
For N worlds, D joints and H control intervals, isolated mode uploads
8*(2D+3ND)+16NH bytes for task data and sample indices. It downloads
8*(N*(6+D)+260) bytes for diagnostics, reward sums, five indicators per
world and final joint positions. Driver traffic, initialization, evaluation,
reset and policy export are excluded. GPU memory still scales with the
trajectory and mini-batch sizes. No external simulation or neural network
framework is required.

`python scripts/verify_resident_ppo.py report.json` checks repeated updates,
ragged batches, ownership, contact failure rollback and matched timing.
The staged control uses `actor_rollout` and `RustPpo.update_cuda`, with both
networks and physics on CUDA and the host mirroring trajectory and Adam
state between calls. Its byte count combines measured rollout copy sizes
with the packed optimizer layout. Both paths start at reset and return a
summary; only the staged control also materializes the terminal frame.
Timings exclude reset, trainer construction, export and file I/O.

`policy_device` and `optimizer_device` distinguish execution from updates.
Use `python scripts/verify_actor.py NEW_DIRECTORY` against a standalone CUDA
wheel. Both timing paths run CUDA joint physics. Times are medians of five
32-step deterministic evaluations after warmup, excluding reset and training.
Different transcendental implementations and accumulated rounding can cause
different long-run policies. Check action and state tolerances and task metrics
rather than binary equality between CPU and GPU actors.

For one matched PPO update including optimization run
`python scripts/benchmark_actor_update.py timing.json`. Each trial starts
from a fresh seeded trainer and fixed goals. By default only inference
changes and the optimizer stays on CPU. Append `--learner` to keep inference
on CUDA and compare CPU and GPU updates. Use `python scripts/verify_learner.py`
for three successive updates including odd batch tails and retry checks. The two paths share the CUDA
physics backend. Results include medians and individual timings in milliseconds
for sampling, updating and the total, excluding scene setup, reset, fresh
trainer construction and file I/O. These are not time-to-convergence figures.
