"""MuJoCo 3.3.1 elliptic condim=3 oracle and native lane parity."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np


def fixture(kind, ax, ay, mu, ratio, z):
    size = ".05" if kind == "sphere" else ".05 .04 .05"
    return f"""<mujoco model="Friction load">
  <option cone="elliptic" timestep=".001" impratio="{ratio}"/>
  <option gravity="{ax} {ay} -9.81" tolerance="1e-14"/>
  <worldbody>
    <geom type="box" name="floor" pos="0 0 -.025" size="3 3 .025" friction="{mu}"/>
  </worldbody>
  <worldbody>
    <body name="load" pos="0 0 {z}">
      <freejoint/>
      <geom name="contact" type="{kind}" size="{size}" mass=".72" friction="{mu}"/>
      <site name="imu"/>
    </body>
  </worldbody>
  <sensor>
    <framepos objtype="site" objname="imu" name="position"/>
    <gyro site="imu" name="gyro"/>
  </sensor>
</mujoco>
"""


def check(binary, folder, params, cuda):
    steps = 400
    xml = folder/"load.xml"
    xml.write_text(fixture(*params))
    controls = folder/"commands.json"
    controls.write_text(json.dumps([[]]*steps))
    native = folder/"load.json"
    subprocess.check_output([binary, "mjcf", xml, native])
    assert json.loads(native.read_bytes())["contact_response"]["cone"] == "elliptic"
    def run(path):
        return subprocess.check_output([binary, "simulate", path, controls, "--stride","1"], timeout=120)
    output = run(xml)
    assert output == run(native)
    rows = [json.loads(r) for r in output.splitlines()[1:]]
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    expected = []
    for _ in range(steps):
        mj.mj_step(m, d)
        force = np.zeros(3)
        for i in range(d.ncon):
            wrench = np.zeros(6)
            mj.mj_contactForce(m, d, i, wrench)
            contact = d.contact[i]
            sign = 1 if m.geom_bodyid[contact.geom2] == 1 else -1
            force += sign * (wrench[:3] @ contact.frame.reshape(3,3))
        omega = np.zeros(3)
        mj.mju_rotVecQuat(omega, d.qvel[-3:], d.qpos[-4:])
        expected.append(np.r_[d.qpos, d.qvel[:3], omega, force])
    def vector(r):
        return r["qpos"] + r["qvel"]
    values = np.array([vector(r)+r["part_force_N"][-1] for r in rows])
    err = np.abs(values - expected)
    assert np.isfinite(err).all() and max(r["ncon"] for r in rows) > 0
    metrics = dict(pos_m=float(err[:,:3].max()), quat=float(err[:,3:7].max()),
                   vel=float(err[:,7:10].max()), spin=float(err[:,10:13].max()),
                   force_N=float(err[:,13:].max()), steady_N=float(err[-1,13:].max()))
    # Replay from each native pre-step state to distinguish one-step
    # consistency from sensitivity of the whole trajectory to state drift.
    local = []
    contact_disagreement = 0
    for i, row in enumerate(rows):
        mj.mj_resetData(m,d)
        if i:
            d.qpos[:] = values[i-1,:7]
            d.qvel[:3] = values[i-1,7:10]
            inv = d.qpos[-4:].copy()
            inv[1:] *= -1
            mj.mju_rotVecQuat(d.qvel[3:], values[i-1,10:13], inv)
        mj.mj_step(m,d)
        contact_disagreement += int(row["ncon"] != d.ncon)
        force = .72*((d.qvel[:3] - (values[i-1,7:10] if i else 0))/m.opt.timestep - m.opt.gravity)
        local.append(float(np.max(np.abs(force-values[i,13:]))))
    metrics["matched_state_peak_N"] = max(local)
    metrics["matched_state_count_differences"] = contact_disagreement
    metrics["mean_force_delta_N"] = float(abs((values[:,13:]-np.array(expected)[:,13:]).mean(axis=0)).max())
    if cuda:
        out = subprocess.check_output([binary, "batch", xml, controls, "--worlds","3",
                                       "--stride","1","--cuda-physics","0"], timeout=120)
        lanes = [json.loads(r)["states"] for r in out.splitlines()[2:]]
        assert all(a == b == c for a,b,c in lanes)
        gpu = np.array([vector(a) for a,_,_ in lanes])
        def resultant(state):
            f = np.zeros(3)
            for hit in state["contacts"]:
                assert {hit["a"], hit["b"]} == {0, 1}
                f += np.array(hit["impulse"]) * (1 if hit["b"] == 1 else -1)
            return f / m.opt.timestep
        forces = np.array([resultant(a) for a,_,_ in lanes])
        metrics["cuda_force_delta_N"] = float(abs(forces-values[:,13:]).max())
        metrics["cuda_delta"] = float(np.abs(gpu-values[:,:13]).max())
    return metrics


CASES = {
    "drop": ("sphere", 0,0,.6,1,.145),
    "rolling": ("sphere", 1,1,.8,1,.05),
    "sliding": ("sphere", 6,8,.12,1,.05),
    "sliding_rotated": ("sphere", 0,10,.12,1,.05),
    "high_ratio": ("sphere", 6,8,.12,8,.05),
    "low_ratio": ("sphere", 6,8,.12,.4,.05),
    "flat": ("box", 0,0,.6,1,.05),
    "shear": ("box", .3,.4,.8,2,.05),
    "diagonal": ("box", 3,4,.18,1,.05),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    assert mj.__version__ == "3.3.1"
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        for key, spec in CASES.items():
            (Path(tmp)/key).mkdir()
            report[key] = check(args.binary, Path(tmp)/key, spec, args.cuda)
            print(key, report[key], flush=True)
    for name, row in report.items():
        assert row["matched_state_count_differences"] == 0, name
        assert row["matched_state_peak_N"] < 1e-5, name
        assert row["force_N"] < 1e-5 and row["steady_N"] < 1e-5, name
        assert max(row[k] for k in ["pos_m","quat","vel","spin"]) < 1e-7, name
        if args.cuda:
            assert row["cuda_force_delta_N"] < 1e-5, name
            assert row["cuda_delta"] < 1e-7, name
    args.output.write_text(json.dumps(report, indent=2))
