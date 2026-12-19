# Rust material camera

The default sensor keeps the original color model and collision surfaces.
The Studio camera traces rays through Rust BVHs on the CPU. Each link owns
a cached tree of triangles, transformed at the current physics tick. Other
parts use the contact geometry. Direct lighting uses a GGX approximation,
deterministic shadow samples and short-range occlusion. The metal and
roughness presets follow the Studio controls. This renderer has no dependency
on OpenGL, Three.js, Blender, Isaac Sim or MuJoCo.

In native Studio click **Rust 相机** to inspect the current frame. Click again
to return to interactive editing. The physical view remains available for
comparing contact proxies. The camera is for inspection and data capture,
not real-time playback. The server will use the configured local arm's
visuals on unchanged links. Editing a link's shape or appearance switches
that link back to its authored physical parts.

## Python usage

```python
from embuddies import World
from embuddies.arm_import import import_arm
from embuddies.record import record

surfaces = []
scene = import_arm("panda.xml", visuals=surfaces)
world = World.load(scene)
try:
    world.attach_visuals(surfaces)
    image = world.render(640, 440, shading="studio", workers=6,
                         shadow_samples=4, visual=True)
    commands = [scene["task"]["goal"]] * 8
finally:
    world.close()
record(scene, commands, "clip.h5", surfaces=surfaces, shading="studio",
       workers=4, shadow_samples=4)
```

Only use trusted local MJCF assets in the supported import dialect. An
attached surface replaces all camera geometry on its body. Fixed-root
surfaces are specified in world coordinates, driven surfaces in link
coordinates. Free objects continue to use physics surfaces. Open OBJ and STL
triangles are valid for appearance only. Normals are synthesized from adjacent
faces. No UV maps, image textures, transparency or physically calibrated
radiometry are supported.

All channels share the primary hit. Shading alone preserves depth, normals
and IDs exactly. Changing surfaces can change silhouettes, depth and labels.
Use the camera_labels attribute for part_id (background 0, names start at 1).
Contact forces use the separate labels attribute. HDF5 files with attached
visuals use embuddies.native.v2 and include local geometry bytes, transforms
and SHA-256 hashes under visuals. Keep those exports private unless you can
redistribute the original assets. Recording without attachments retains v1.
The pick controller still uses the recorded collision sensor for localization.

## Verification

Run `python scripts/camera_audit.py OUTPUT` with EMB_PANDA_XML set. The
script compares the sensor with material shading on each geometry, checks
single-worker and six-worker outputs byte for byte, and saves three views.
Timings are warm medians of three captures at 640 by 440, four shadow samples
per light, excluding geometry import, BVH construction and PNG encoding.

Run `python /path/to/scripts/verify_camera_replay.py` from outside the repo
with the native-only wheel and EMB_PANDA_XML. This records a ten-frame
Panda motion, unsets the asset location and verifies all four image channels
and label order for every frame using the embedded meshes.

## Standalone Rust worker

Build with `cargo build --locked --release -p emb-cli` and use the resulting
binary directly. No Python interpreter is required for these two commands.

```sh
emb mesh recipe.json part.stl
emb capture part.stl inspection --finish satin --workers 6
```

Use --scale 0.001 for millimetre OBJ or STL inputs. The second argument
must be a new folder. The camera frames the asset in its original coordinate
system with Z up, above a synthetic support. The surface may be open.
The 640 by 480 outputs are rgb.bmp, depth.f32, ids.u16, normal.f32 and
camera.json (written last). Raw files are little-endian, row-major, starting
at the top left. Background, support and object IDs are 0, 1 and 2.
The metadata gives pixel intrinsics and world axes. At pixel (u,v) with
positive depth z the world point is origin + z * (forward + (u-cx)/fx *
right + (v-cy)/fy * down). No physics step or image generation service
is involved in this single asset inspection.

## Rust CUDA camera

Build the wheel with EMB_CUDA_BUILD=1 and Rust's nvptx64-nvidia-cuda
target as described in [the CUDA notes](cuda.md). This path uses the
NVIDIA driver. It does not require Torch, Blender, MuJoCo or a display.
CPU rendering remains the default. In native Studio the CPU/CUDA button
selects the camera device for the Rust view and HDF5 export independently
of the physics backend. GPU failures are surfaced, never silently retried
as CPU captures. Button availability reflects kernel compilation, not
driver availability. The first use can include CUDA JIT compilation.

```python
from embuddies import World
from embuddies.record import record

world = World.load(scene)
try:
    world.attach_visuals(surfaces)
    config = dict(visual=True, shading="studio", shadow_samples=4, cuda_device=0)
    image = world.render(320, 240, **config)
    # Each row contains joint coordinates and free-body position/quaternion.
    # Supply distinct qpos rows from rollouts of the same model.
    views = world.render(160, 120, poses=qpos_rows, **config)
    print(world.camera_stats())
finally:
    world.close()
record(scene, commands, "gpu-episode.h5", surfaces=surfaces, cuda_device=0,
       shading="studio", shadow_samples=4, batch_size=16)
```

A batch accepts 1–256 poses with at most 4,194,304 total pixels and 128 MiB
of per-pose descriptors combined. Camera calibration, geometry and material
tables are shared by the callers. The four output arrays have a leading
pose dimension. A pose batch has no single tick. Rendering does not advance
the live state. The recorder copies the control, force and qpos at each
post-action tick and renders bounded batches, including the final partial
batch. HDF5 records camera_device, camera_batch_size and camera_gpu. The
latter counts device buffer capacity, excluding CUDA context and module
overhead. GPU acceleration covers ray traversal and shading. Articulation
frames, top-level BVH construction, transfers and storage still use the host.

The kernel shares Rust intersection and material code with the CPU.
Static link BVHs and triangles remain resident while the rig is unchanged.
Approximate power and exponential operations in the color transfer can give
small RGB differences. Run `python scripts/verify_cuda_camera.py OUTPUT`
with EMB_PANDA_XML set for a paired 640 x 440 benchmark, a 48-frame
multi-pose check and a 19-frame HDF5 comparison. Timings include host
preparation, transfer and NumPy output. Five warm captures per backend
are summarized by the median. The checks require exact depth, normal
and segmentation agreement and a maximum one-level RGB difference on
the tested scenes. The script does not assert a minimum speedup.

### Training across live worlds

```python
from embuddies.contact import ContactWorld

batch = ContactWorld(scene, count=8, workers=4, cuda=True, ordinal=0)
batch.attach_visuals(surfaces)
try:
    observations = batch.step(actions, steps=10)
    images = batch.render(160, 120, indices=[7, 1, 4], visual=True,
                          shading="studio", shadow_samples=2)
    assert images["tick"] == observations[7]["tick"]
finally:
    batch.release_camera()
```

The physics batch may run on CPU or CUDA. The batched camera always uses
CUDA, by default on the same ordinal. Indices preserve order and may
repeat. Omit them to capture every world in batches of up to 256. The
state is frozen within one Rust call. GPU dynamics currently retain a host
copy of committed state, so this is not a zero-copy GPU training pipeline.
For an eight-world selection, motion and restore test run
`python scripts/verify_parallel_camera.py OUTPUT` with EMB_PANDA_XML set.
