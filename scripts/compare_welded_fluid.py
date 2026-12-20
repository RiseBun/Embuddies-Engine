"""Compare welded body fluid wrenches with the unmodified MuJoCo 3.3.1 model."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    assert mj.__version__ == "3.3.1"
    xml = args.source/"test/engine/testdata/derivative/tumbling_thin_object.xml"
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    expected = []
    for i in range(501):
        if i:
            mj.mj_step(model, data)
        # Embuddies exports world angular velocity, MuJoCo free joints use local.
        omega = np.zeros(3)
        mj.mju_rotVecQuat(omega, data.qvel[3:], data.qpos[3:])
        expected.append(np.r_[data.qpos, data.qvel[:3], omega])
    assert np.max(np.abs(np.array(expected)[:, 10:])) > 1.
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        u = Path(tmp)/"u.json"
        doc = Path(tmp)/"scene.json"
        u.write_text(json.dumps([[]]*500))

        def run(*opts):
            return subprocess.check_output([args.binary, *opts], timeout=240)

        def vector(row):
            return row["qpos"]+row["qvel"]

        run("mjcf", xml, doc)
        raw = run("simulate", xml, u, "--stride", "1")
        assert raw == run("simulate", doc, u, "--stride", "1")
        serial = np.array([vector(json.loads(s)) for s in raw.splitlines()])
        for mode in (["serial", "parallel", "cuda"] if args.cuda else ["serial", "parallel"]):
            actual = serial
            if mode != "serial":
                opts = ["--cuda-physics", "0"] if mode == "cuda" else ["--workers", "3"]
                out = run("batch", xml, u, "--stride", "1", "--worlds", "3", *opts)
                lanes = [json.loads(s)["states"] for s in out.splitlines()[1:]]
                assert all(a == b == c for a, b, c in lanes)
                actual = np.array([vector(a) for a, _, _ in lanes])
            err = np.abs(actual - expected)
            report[mode] = dict(steps=500, pos=float(err[:, :3].max()),
                                quat=float(err[:, 3:7].max()), velocity=float(err[:, 7:10].max()),
                                omega=float(err[:, 10:].max()))
            print(mode, report[mode], flush=True)
            np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
