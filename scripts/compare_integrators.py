"""Compare time integration on coupled drives, ballistic and rotating bodies."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import mujoco as mj
from compare_mjcf import check, ROOT


def lanes(binary, folder, xml, controls, cuda):
    path = folder/"controls.json"
    path.write_text(json.dumps(controls.tolist()))
    results = {}
    for k, options in [("one", ["--workers", "1"]), ("pool", ["--workers", "3"]),
                       ("cuda", ["--cuda-physics", "0"])]:
        if not cuda and k == "cuda":
            continue
        output = subprocess.check_output([binary, "batch", xml, path, "--worlds", "7",
                                          "--stride", "5", *options], timeout=180)
        header, *stream = map(json.loads, output.splitlines())
        assert header["cpu_workers"] == {"one": 1, "pool": 3, "cuda": 0}[k]
        assert [r["tick"] for r in stream] == list(range(0, len(controls)*5+1, 5))
        results[k] = np.array([[s["qpos"]+s["qvel"] for s in r["states"]] for r in stream])
    np.testing.assert_array_equal(results["one"], results["pool"])
    assert np.ptp(results["pool"][-1,:,0]) > .001
    if cuda:
        np.testing.assert_allclose(results["cuda"], results["one"], rtol=1e-8, atol=1e-8)
    return {k: float(abs(v-results["one"]).max()) for k,v in results.items()}


def spin(binary, folder, xml, u, cuda):
    # The native stream stores world angular velocity. MuJoCo free joints
    # store body angular velocity, so convert with the post-step quaternion.
    raw = folder/"spin.json"
    scene = json.loads(subprocess.check_output([binary, "mjcf", xml]))
    body = next(b for b in scene["bodies"] if b["id"] == "satellite")
    body["omega"] = [2.1, -1.7, .9]
    raw.write_text(json.dumps(scene))
    controls = folder/"spin-controls.json"
    controls.write_text(json.dumps(u.tolist()))
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    d.qvel[-3:] = body["omega"]
    expected = []
    for ctrl in u:
        d.ctrl[:] = ctrl
        mj.mj_step(m, d)
        omega = np.zeros(3)
        mj.mju_rotVecQuat(omega, d.qvel[-3:], d.qpos[-4:])
        expected.append(np.r_[d.qpos[-4:], omega])
    out = {}
    for gpu in ([False, True] if cuda else [False]):
        opts = ["--cuda-physics", "0"] if gpu else []
        data = subprocess.check_output([binary,"batch",raw,controls,"--stride","1",*opts], timeout=180)
        rows = [json.loads(s)["states"][0] for s in data.splitlines()[2:]]
        actual = np.array([r["qpos"][-4:]+r["qvel"][-3:] for r in rows])
        out["cuda" if gpu else "cpu"] = float(abs(actual-expected).max())
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cuda", action="store_true")
    a = p.parse_args()
    assert mj.__version__ == "3.3.1"
    template = (ROOT/"examples/instrumented.xml").read_text()
    t = np.arange(800)*.001
    u = np.stack([.21*np.sin(4*t), .4*np.sin(8*t), .35*np.cos(5*t)], axis=1)
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for mode in ["Euler", "implicitfast", "implicit", "RK4"]:
            xml = folder/(mode+".xml")
            # Free flight shares a world with the controlled mechanism.
            text = template.replace("<option ", f'<option integrator="{mode}" ')
            text = text.replace("</worldbody>", """<body name="satellite" pos=".72 0 6">
                <freejoint/><geom type="box" mass=".7" size=".05 .11 .07"/>
                </body></worldbody>""")
            xml.write_text(text)
            report[mode] = check(a.binary, folder, xml, u, a.cuda)
            report[mode]["lanes"] = lanes(a.binary, folder, xml,
                u[::5,None,:] * np.linspace(-1,1,7)[None,:,None], a.cuda)
            report[mode]["spin"] = spin(a.binary, folder, xml, u, a.cuda)
            print(mode, report[mode], flush=True)
        xml.write_text(text.replace('integrator="RK4"', 'integrator="bad"'))
        assert subprocess.run([a.binary, "mjcf", xml], capture_output=True).returncode != 0
    a.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
