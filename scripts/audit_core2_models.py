"""Assess native XML support separately from rigid-stage and compiled-array replay."""
import json
from pathlib import Path
import subprocess
import sys
from collections import Counter

import gzip


def evaluate(binary, path, export=None):
    import mujoco as mj
    import numpy as np
    try:
        model = mj.MjModel.from_xml_path(str(path))
    except ValueError:
        return "reference_load_error", "reference rejected XML"
    if not model.nv:
        return "static", "zero DOFs"
    steps = 64
    rng = np.random.default_rng(2026)
    f = rng.uniform(-.02, .02, (steps, model.nv))
    c = rng.uniform(-.1, .1, (steps, model.nu))
    req = dict(op="step", file=str(path.resolve()),
               forces=f.tolist(), controls=c.tolist())
    run = subprocess.run([binary, "core2"], input=json.dumps(req)+"\n", text=True,
                         capture_output=True, timeout=45)
    if run.returncode:
        if run.returncode != 2 or "emb core2:" not in run.stderr:
            raise RuntimeError((path, run.returncode, run.stderr[:120]))
        reason = run.stderr.split("emb core2:")[-1].strip()[:120]
        return ("nonconverged" if "did not converge" in reason else "unsupported"), reason
    states = json.loads(run.stdout)["states"]
    if len(states) != steps:
        raise ValueError("missing states")
    d = mj.MjData(model)
    peak = 0.
    reference = []
    for i, (time, q, v) in enumerate(states):
        d.qfrc_applied[:] = f[i]
        d.ctrl[:] = c[i]
        mj.mj_step(model, d)
        reference.append([d.time, *d.qpos, *d.qvel])
        diff = np.abs(np.r_[time, q, v] - np.r_[d.time, d.qpos, d.qvel])
        if not np.isfinite(diff).all():
            raise ValueError("nonfinite state")
        peak = max(peak, float(diff.max()))
    if export is not None and peak <= 1e-8:
        export.append((req, reference))
    return ("pass" if peak <= 1e-8 else "mismatch"), str(peak)


if __name__ == "__main__":
    if "--replay" in sys.argv:
        import math
        with gzip.open(sys.argv[3], "rt") as f:
            records = json.load(f)
        if not records:
            raise ValueError("empty replay")
        for req, reference in records:
            req["file"] = str(Path(sys.argv[2]) / req["file"])
            run = subprocess.run([sys.argv[1], "core2"], input=json.dumps(req)+"\n",
                                 text=True, capture_output=True, check=True, timeout=60)
            states = json.loads(run.stdout)["states"]
            peak = 0.
            for (time, q, v), expected in zip(states, reference, strict=True):
                for a, b in zip([time, *q, *v], expected, strict=True):
                    if not math.isfinite(a) or abs(a-b) > 1e-8:
                        raise ValueError((req["file"], a, b))
                    peak = max(peak, abs(a-b))
            print(req["file"], len(states), peak)
        sys.exit(0)
    import mujoco as mj
    if mj.__version__ != "3.3.1":
        raise ValueError("expected MuJoCo 3.3.1")
    root = Path(sys.argv[2])
    results = {}
    records = []
    for path in sorted(root.rglob("*.xml")):
        name = path.relative_to(root).as_posix()
        results[name] = evaluate(sys.argv[1], path, records)
        if results[name][0] == "pass":
            records[-1][0]["file"] = name
    if len(sys.argv) > 4:
        with gzip.open(sys.argv[4], "wt") as f:
            json.dump(records, f, allow_nan=False)
    counts = Counter(v[0] for v in results.values())
    print(counts)
    Path(sys.argv[3]).write_text(json.dumps(results, indent=2)+"\n", encoding="utf8", newline="\n")
    # For the pinned upstream suites, fail on loss of previously verified coverage.
    baseline = Path(__file__).resolve().parents[1] / "docs" / (
        "core2-direct-models.json" if root.name == "model" else "core2-direct-tests.json"
    )
    if root.name in ("model", "test") and baseline.exists():
        previous = json.loads(baseline.read_text(encoding="utf8"))
        for name, (status, _) in previous.items():
            if status == "pass" and results.get(name, ["missing"])[0] != "pass":
                raise SystemExit("lost reference case: " + name)
    if counts["mismatch"] or not results:
        raise SystemExit(1)
