"""Round trip actual robot imagery through the Studio exporter and native wheel.

Run outside the source checkout with EMB_PANDA_XML set. No model files are
needed for the replay after the clip has been written.
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

from embuddies import World, _native
from embuddies.native_studio import compile_native, export_trace
from embuddies.tabletop import tabletop


def capture(folder):
    scene = tabletop(os.environ["EMB_PANDA_XML"])
    scene.update(camera=[.29, -1.2, .44], axes=[1, 0, 0, 0, 0, 1])
    model = compile_native(scene, folder)
    try:
        action = scene["task"]["goal"].copy()
        action[0] += .45
        frames = [{}]
        for _ in range(10):
            for _ in range(10):
                obs = model.world.step(action)
            frames.append(dict(q=obs.qpos, v=obs.qvel, tick=obs.tick, action=action))
        trace = dict(frames=frames, mode="position", success=False)
        export_trace(folder, trace, folder / "clip.h5")
    finally:
        model.world.close()


def verify(h):
    assert h.attrs["schema"] == "embuddies.native.v2"
    assert np.any(h["part_id"][0] != h["part_id"][-1])
    surfaces = []
    for i in range(len(h["visuals"])):
        row = h["visuals"][str(i)]
        raw = row[:].tobytes()
        assert hashlib.sha256(raw).hexdigest() == row.attrs["sha256"]
        surfaces.append(dict(json.loads(row.attrs["surface"]), data=raw))
    assert len(surfaces) > 10
    w = World.load(json.loads(h["scene_json"][:].tobytes()))
    try:
        w.attach_visuals(surfaces)
        for i in range(len(h["tick"])):
            view = w.replay_view(h["qpos"][i].tolist())
            try:
                frame = view.render(160, 120, shading=h.attrs["shading"], workers=2,
                                    shadow_samples=int(h.attrs["shadow_samples"]), visual=True)
                assert [list(x) for x in frame["camera_labels"]] == json.loads(h.attrs["camera_labels"])
                for key in ("rgb", "depth", "normal", "part_id"):
                    np.testing.assert_array_equal(frame[key], h[key][i])
            finally:
                view.close()
        print("REPLAY_OK", len(surfaces), h.attrs["frames"],
              len(frame["camera_labels"]), h["contact_force"].shape)
    finally:
        w.close()


if __name__ == "__main__":
    assert not _native.HAS_MUJOCO
    with tempfile.TemporaryDirectory() as tmp:
        capture(Path(tmp))
        del os.environ["EMB_PANDA_XML"]
        with h5py.File(Path(tmp) / "clip.h5") as clip:
            verify(clip)
    assert not ({"bpy", "mujoco", "scipy", "trimesh", "torch"} & set(sys.modules))
