"""Assess native XML support separately from rigid-stage and compiled-array replay."""
import json
from pathlib import Path
import subprocess
import sys
from collections import Counter

import mujoco as mj
import numpy as np


def evaluate(binary, path):
    try:
        model = mj.MjModel.from_xml_path(str(path))
    except ValueError:
        return "reference_load_error", "reference rejected XML"
    if not model.nv:
        return "static", "zero DOFs"
    if model.nv > 512:
        return "unsupported", "velocity capacity"
    steps = 64
    rng = np.random.default_rng(2026)
    f = rng.uniform(-.02, .02, (steps, model.nv))
    c = rng.uniform(-.1, .1, (steps, model.nu))
    req = dict(op="step", xml=path.read_text(encoding="utf-8-sig"),
               forces=f.tolist(), controls=c.tolist())
    run = subprocess.run([binary, "core2"], input=json.dumps(req)+"\n", text=True,
                         capture_output=True, timeout=45)
    if run.returncode:
        if run.returncode != 2 or "emb core2:" not in run.stderr:
            raise RuntimeError((path, run.returncode, run.stderr[:120]))
        return "unsupported", run.stderr.split("emb core2:")[-1].strip()[:120]
    states = json.loads(run.stdout)["states"]
    if len(states) != steps:
        raise ValueError("missing states")
    d = mj.MjData(model)
    peak = 0.
    for i, (time, q, v) in enumerate(states):
        d.qfrc_applied[:] = f[i]
        d.ctrl[:] = c[i]
        mj.mj_step(model, d)
        diff = np.abs(np.r_[time, q, v] - np.r_[d.time, d.qpos, d.qvel])
        if not np.isfinite(diff).all():
            raise ValueError("nonfinite state")
        peak = max(peak, float(diff.max()))
    return ("pass" if peak <= 1e-8 else "mismatch"), str(peak)


if __name__ == "__main__":
    if mj.__version__ != "3.3.1":
        raise ValueError("expected MuJoCo 3.3.1")
    root = Path(sys.argv[2])
    results = {}
    for path in sorted(root.rglob("*.xml")):
        results[path.relative_to(root).as_posix()] = evaluate(sys.argv[1], path)
    counts = Counter(v[0] for v in results.values())
    print(counts)
    Path(sys.argv[3]).write_text(json.dumps(results, indent=2)+"\n", encoding="utf8", newline="\n")
    if counts["mismatch"] or not results:
        raise SystemExit(1)
