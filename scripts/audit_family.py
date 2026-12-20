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
                    if i:
                        for _ in range(scene["task"].get("decimation", 10)):
                            world.step(demo["actions"][i-1].tolist())
                    x = world.observe()
                    assert x.tick == obs["tick"][i]
                    for k in ("qpos", "qvel"):
                        err = np.abs(obs[k][i] - getattr(x, k)).max()
                        assert np.isfinite(err) and err <= 1e-10, (k, i, err)
                        peak = max(peak, float(err))
                    if "rgb" in obs:
                        frame = world.render(160, 120)
                        for key in ("rgb", "part_id", "depth", "normal"):
                            np.testing.assert_array_equal(frame[key], obs[key][i])
                        frames += 1
                samples += n
                successes += int(demo.attrs["success"])
            finally:
                world.close()
        return dict(worlds=int(f.attrs["world_count"]), episodes=len(f["data"]),
                    samples=samples, frames=frames, successes=successes,
                    peak_state_error=peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    print(json.dumps(audit(parser.parse_args().file)))
