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
