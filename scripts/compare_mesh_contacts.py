"""Report trajectory deviations on unmodified upstream mesh fixtures."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary", type=Path)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    assert mj.__version__ == "3.3.1"
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        u = Path(tmp)/"actions.json"
        steps = 500
        u.write_text(json.dumps([[]]*steps))
        for name in ("capsule_mesh", "long_box", "edge_edge", "stacked_boxes"):
            xml = args.source/"test/engine/testdata/collision_convex"/(name+".xml")
            m = mj.MjModel.from_xml_path(str(xml))
            d = mj.MjData(m)
            assert m.nu == 0 and m.nq == m.njnt*7 and m.njnt > 0
            rows = subprocess.check_output(
                [args.binary, "simulate", xml, u, "--stride", "1"], timeout=180)
            q = np.array([json.loads(row)["qpos"] for row in rows.splitlines()])
            assert q.shape == (steps+1, m.nq) and np.isfinite(q).all()
            ref = [d.qpos.copy()]
            for _ in range(steps):
                mj.mj_step(m, d)
                ref.append(d.qpos.copy())
            actual = q.reshape(steps+1, -1, 7)
            oracle = np.array(ref).reshape(actual.shape)
            pos = np.linalg.norm(actual[:, :, :3] - oracle[:, :, :3], axis=-1)
            cosine = abs((actual[:, :, 3:]*oracle[:, :, 3:]).sum(axis=-1))
            angle = 2*np.arccos(cosine.clip(0, 1))
            assert pos[0].max() < 1e-10 and angle[0].max() < 1e-6
            report[name] = dict(steps=steps, bodies=m.njnt, dt=m.opt.timestep,
                                peak_origin_m=float(pos.max()), final_origin_m=float(pos[-1].max()),
                                peak_rotation_rad=float(angle.max()))
            print(name, report[name], flush=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
