"""Compare 32 paired rotation trials against matched MuJoCo endpoints.

Run verify_rotation.py twice in the baseline and current environments.
Pass both JSON files and a destination to this script with MuJoCo 3.3.1.
"""
import json
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from verify_stack import scene, reference


def endpoint(row, angle):
    spec = scene(1, angle, row["speed"], row["mu"])
    obj = spec["bodies"][1]
    obj["pos"][-1] = row["size"][2]/2
    obj["parts"][0].update(size=row["size"], density=row["density"])
    t = (angle+row["yaw"])/2
    obj["quat"] = [np.cos(t), 0., 0., np.sin(t)]
    m, d = reference(spec)
    mj.mj_step(m, d, nstep=700)
    x, y = d.qpos[:2]
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c*x+s*y, -s*x+c*y])


if __name__ == "__main__":
    assert mj.__version__ == "3.3.1"
    old, new = (json.loads(Path(path).read_bytes()) for path in sys.argv[1:3])
    assert len(old) == len(new) == 32
    rows = []
    for i, (a, b) in enumerate(zip(old,new)):
        for field in ("yaw", "rotation", "speed", "mu", "density", "size"):
            assert a[field] == b[field]
        for tag, angle in (("base",0.), ("rotated",a["rotation"])):
            target = endpoint(a,angle)
            row = dict(index=i, pose=tag, reference_xy_m=target.tolist())
            for label, run in (("old",a),("new",b)):
                row[label] = float(1000*np.linalg.norm(np.subtract(run[tag][:2], target)))
            rows.append(row)
    summary = {}
    for label in ("old", "new"):
        errors = np.array([x[label] for x in rows])
        summary[label] = dict(mean_mm=errors.mean(), median_mm=np.median(errors), max_mm=errors.max())
    print(summary)
    Path(sys.argv[3]).write_text(json.dumps(dict(summary=summary, rows=rows), indent=2, allow_nan=False))
    assert summary["new"]["mean_mm"] < summary["old"]["mean_mm"]
