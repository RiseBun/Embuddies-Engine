"""Matched-state time series for fixed and routed tendon transmissions."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def compare(binary, folder, xml, actions, cuda):
    def run(*args):
        return subprocess.check_output([binary, *args], timeout=180)
    doc = folder/(xml.stem+".json")
    run("mjcf", xml, doc)
    raw = folder/"commands.json"
    raw.write_text(json.dumps(actions.tolist()))
    data = run("simulate", xml, raw, "--stride", "1")
    assert data == run("simulate", doc, raw, "--stride", "1")
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    names = [m.sensor(i).name for i in range(m.nsensor)]
    def vector(row):
        return row["qpos"] + row["qvel"] + [row["sensors"][k][0] for k in names]
    native = np.array([vector(json.loads(s)) for s in data.splitlines()])
    oracle = []
    for ctrl in [None, *actions]:
        if ctrl is not None:
            d.ctrl[:] = ctrl
            mj.mj_step(m,d)
        mj.mj_forward(m,d)
        oracle.append(np.r_[d.qpos, d.qvel, d.sensordata])
    error = abs(native-np.array(oracle))
    metrics = dict(steps=len(actions), q=float(error[:,:m.nq].max()),
                   v=float(error[:,m.nq:2*m.nq].max()), sensors=float(error[:,2*m.nq:].max()))
    assert np.ptp(native[:,0])>.005 and np.ptp(native[:,1])>.002
    for gpu in ([False,True] if cuda else [False]):
        opts = ["--cuda-physics", "0"] if gpu else ["--workers","3"]
        out = run("batch", xml, raw, "--stride", "1", "--worlds", "3", *opts)
        lanes = [json.loads(s)["states"] for s in out.splitlines()[1:]]
        assert all(a==b==c for a,b,c in lanes)
        actual = np.array([vector(a) for a,_,_ in lanes])
        metrics["cuda" if gpu else "parallel"] = float(abs(actual-native).max())
    print(xml.stem, metrics, flush=True)
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    assert mj.__version__ == "3.3.1"
    t = np.arange(700)*.001
    commands = np.column_stack((.55*np.cos(9*t), .35*np.sin(13*t)))
    template = (ROOT/"examples/tendons.xml").read_text()
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        chain = template.replace('    </body>\n    <body name="rail.R" pos=".28 0 .46">',
                                 '    <body name="rail.R" pos=".51 0 -.14">').replace(
                                     '  </worldbody>', '    </body>\n  </worldbody>')
        servo = chain.replace('<velocity tendon="cable" kv=".7"',
                              '<position tendon="cable" kp="1.5" kv=".32" gear=".4"')
        for name, model in [("parallel",template), ("serial",servo)]:
            for mode in ["Euler","RK4","implicitfast","implicit"]:
                key = name+"_"+mode
                xml = folder/(key+".xml")
                xml.write_text(model.replace("implicitfast",mode))
                report[key] = compare(args.binary,folder,xml,commands,args.cuda)
    args.output.write_text(json.dumps(report,indent=2))
    for k,r in report.items():
        assert max(v for key,v in r.items() if key!="steps") < 1e-8, k


if __name__ == "__main__":
    main()
