"""Rotate the entire rigid setup and compare endpoints in the starting frame."""
from pathlib import Path
import json
import sys

import numpy as np
from embuddies.contact import ContactWorld
from verify_stack import scene


def trial(theta, yaw, speed, mu, density, size):
    spec = scene(1, theta, speed, mu)
    obj = spec["bodies"][1]
    obj["parts"][0].update(size=size.tolist(), density=density)
    obj["pos"][-1] = size[2]/2
    a = (theta+yaw)/2
    obj["quat"] = [np.cos(a), 0., 0., np.sin(a)]
    world = ContactWorld(spec)
    for _ in range(2):
        result = world.step([[]], 350)[0]["bodies"]["b0"]
    c, s = np.cos(theta), np.sin(theta)
    x, y, z = result["pos"]
    return np.array([x*c+y*s, -x*s+y*c, z])


if __name__ == "__main__":
    rng = np.random.default_rng(2048)
    rows = []
    for _ in range(32):
        yaw = rng.uniform(-np.pi, np.pi)
        phi = rng.uniform(-np.pi, np.pi)
        speed = rng.uniform(.25, 1.05)
        mu = rng.uniform(.2, .72)
        density = rng.uniform(260., 5400.)
        size = rng.uniform([.075,.075,.018], [.18,.18,.05])
        left, right = (trial(theta, yaw, speed, mu, density, size) for theta in (0., phi))
        rows.append(dict(yaw=yaw, rotation=phi, speed=speed, mu=mu, density=density,
                         size=size.tolist(), base=left.tolist(), rotated=right.tolist(),
                         difference_mm=float(1000*np.linalg.norm(right-left))))
    errors = np.array([r["difference_mm"] for r in rows])
    print("rotation error median/max mm", np.median(errors), errors.max())
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2, allow_nan=False))
    if "--baseline" not in sys.argv:
        assert errors.max() < .1
