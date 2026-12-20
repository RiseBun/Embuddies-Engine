"""Long-horizon drift of the top body in passive rigid stacks, CPU."""
import json
from pathlib import Path
import sys
import numpy as np
from embuddies.contact import ContactWorld
from verify_stack import scene


def trial(n):
    world = ContactWorld(scene(n, 0., 0., .7))
    log = []
    for _ in range(100):
        data = world.step([[]], 100)[0]
        body = data["bodies"][f"b{n-1}"]
        log.append([data["tick"], *body["pos"], *body["velocity"]])
    a = np.array(log)
    peak = np.linalg.norm(a[:,1:3], axis=1).max()*1000
    jitter = np.ptp(a[-10:,3])*1e6
    print(n, "peak xy mm", peak, "tail z1s um", jitter, "final z", a[-1,3], flush=True)
    return dict(peak_mm=peak, tail_um=jitter, height_m=a[-1,3], trace=log)


if __name__ == "__main__":
    results = {n:trial(n) for n in [4,8,12]}
    Path(sys.argv[1]).write_text(json.dumps(results, indent=2, allow_nan=False))
    if "--baseline" not in sys.argv:
        for n, row in results.items():
            assert row["peak_mm"] < .2
            assert row["tail_um"] < 20
            assert abs(row["height_m"]-(.05*n-.025)) < .0002
