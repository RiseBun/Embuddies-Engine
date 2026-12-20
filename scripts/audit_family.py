"""Replay a generated native HDF5 dataset independently of the policy."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
from embuddies import World


def audit(path):
    peak = 0.
    samples = frames = successes = 0
    with h5py.File(path) as f:
        assert f.attrs["backend"] == "rust"
        for demo in f["data"].values():
            scene = json.loads(demo["scene.json"][()])
            world = World.load(scene, backend="rust")
            try:
                obs = demo["observations"]
                n = len(demo["actions"])
                assert all(len(field) == n+1 for field in obs.values())
                for i in range(n+1):
                    sums = np.zeros((len(world.labels), 3))
                    first = np.full(len(world.labels), -1)
                    active = np.zeros(len(world.labels), dtype=int)
                    if i:
                        for j in range(demo.attrs.get("interval_steps",scene.get("task",{}).get("decimation",10))):
                            world.step(demo["actions"][i-1].tolist())
                            touched = set()
                            for hit in world.contacts():
                                for key, sign in (("a", -1), ("b", 1)):
                                    part = world.labels.index(hit[key])
                                    sums[part] += sign*np.asarray(hit["impulse"])
                                    touched.add(part)
                            for part in touched:
                                if first[part] < 0:
                                    first[part] = j
                                active[part] += 1
                    if "interval_parts" in demo.attrs:
                        assert json.loads(demo.attrs["interval_parts"]) == list(map(list, world.labels))
                        np.testing.assert_array_equal(obs["part_impulse"][i], sums)
                        np.testing.assert_array_equal(obs["part_first"][i], first)
                        np.testing.assert_array_equal(obs["part_steps"][i], active)
                    if "part_force" in obs:
                        parts=np.zeros_like(sums)
                        for hit in world.contacts():
                            parts[world.labels.index(hit["a"])]-=hit["force"]
                            parts[world.labels.index(hit["b"])]+=hit["force"]
                        np.testing.assert_allclose(obs["part_force"][i],parts,rtol=0,atol=1e-10)
                    x = world.observe()
                    assert x.tick == obs["tick"][i]
                    for k in ("qpos", "qvel"):
                        err = np.abs(obs[k][i] - getattr(x, k)).max()
                        assert np.isfinite(err) and err <= 1e-10, (k, i, err)
                        peak = max(peak, float(err))
                    if "rgb" in obs:
                        camera = demo["camera"].attrs
                        studio = camera.get("studio", False)
                        frame = world.render(160, 120,visual=bool(camera.get("visual", False)),
                                             shading="studio" if studio else "sensor",
                                             shadow_samples=4 if studio else 1)
                        for key in ("rgb", "part_id", "depth", "normal"):
                            np.testing.assert_array_equal(frame[key], obs[key][i])
                        frames += 1
                samples += n
                if f.attrs["schema"] != "embuddies.replays.v1":
                    successes += int(demo.attrs["success"])
                else:
                    successes = None
            finally:
                world.close()
        return dict(worlds=int(f.attrs["world_count"]), episodes=len(f["data"]),
                    samples=samples, frames=frames, successes=successes,
                    peak_state_error=peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    print(json.dumps(audit(parser.parse_args().file)))
