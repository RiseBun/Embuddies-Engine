"""End-to-end native sensor checks against MuJoCo, with no reference in the engine."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parents[1]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
parser.add_argument("report", type=Path)
parser.add_argument("--cuda", action="store_true")
args = parser.parse_args()
model = ROOT/"examples/instrumented.xml"
m = mj.MjModel.from_xml_path(str(model))
d = mj.MjData(m)
i = np.arange(1000)
actions = np.column_stack((.21*np.sin(.004*i), .4*np.sin(.008*i), .35*np.cos(.005*i)))
names = [m.sensor(j).name for j in range(m.nsensor)]
ref = []
for ctrl in [None, *actions]:
    if ctrl is not None:
        d.ctrl[:] = ctrl
        mj.mj_step(m, d)
    mj.mj_forward(m, d)
    ref.append({k: d.sensor(k).data.copy() for k in names})


def compare(rows, expected):
    assert len(rows) == len(expected) and all(set(r["sensors"]) == set(names) for r in rows)
    errors = {}
    for k in names:
        x = np.array([r["sensors"][k] for r in rows])
        y = np.array([r[k] for r in expected])
        assert x.shape == y.shape and np.isfinite(x).all()
        errors[k] = float(abs(x-y).max())
    return errors


with tempfile.TemporaryDirectory() as tmp:
    def run(*argv):
        return subprocess.check_output([args.binary.resolve(), *argv], timeout=180)
    raw = Path(tmp)/"actions.json"
    raw.write_text(json.dumps(actions.tolist()))
    doc = Path(tmp)/"scene.json"
    run("mjcf", model, doc)
    result = run("simulate", model, raw, "--stride", "1")
    assert result == run("simulate", doc, raw, "--stride", "1")
    metrics = {"serial": compare([json.loads(s) for s in result.splitlines()], ref)}
    for gpu in ([False, True] if args.cuda else [False]):
        opts = ["--cuda-physics", "0"] if gpu else []
        data = run("batch", model, raw, "--stride", "1", "--worlds", "3", *opts)
        lanes = [json.loads(s)["states"] for s in data.splitlines()[2:]]
        assert all(a == b == c for a,b,c in lanes)
        metrics["cuda" if gpu else "parallel"] = compare([a for a,_,_ in lanes], ref[1:])
    for before, after in [('site="imu"', 'site="missing"'), ('<gyro ', '<gyro noise="1" '),
                          ('<gyro ', '<unsupported '), ('name="time"', 'name="slide"')]:
        bad = Path(tmp)/"invalid.xml"
        bad.write_text(model.read_text().replace(before, after))
        assert subprocess.run([args.binary.resolve(), "simulate", bad, raw],
                              capture_output=True, timeout=30).returncode != 0
    print(metrics)
    assert all(max(errors.values()) < 1e-8 for errors in metrics.values())
    args.report.write_text(json.dumps(dict(reference=mj.__version__, steps=len(actions),
                                           max_abs_error=metrics), indent=2))
