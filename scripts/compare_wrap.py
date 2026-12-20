"""Tendon routing parity against MuJoCo 3.3.1, including switching paths."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np
from compare_tendons import ROOT, compare


def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    assert mj.__version__ == "3.3.1"
    t = np.arange(700)*.001
    actions = np.column_stack((.55*np.cos(9*t), .35*np.sin(13*t)))
    base = (ROOT/"examples/wrap.xml").read_text()
    sphere = base.replace('type="cylinder"', 'type="sphere"', 1).replace('.11 .09', '.11')
    inside = base.replace('0 0 .65', '0 0 .45').replace('.48">', '.62">').replace('.49">', '.64">')
    mobile = base.replace('<geom name="roller"', '<body name="carriage"><joint name="guide" type="slide" axis="0 0 1"/><geom name="roller"').replace(
        '<geom name="shaft"', '</body><geom name="shaft"').replace('<actuator>', '<actuator><motor joint="guide" ctrlrange="-5 5"/>')
    cases = {
        "helix": (base, actions),
        "sphere": (sphere, actions),
        "opposite": (base.replace("0 0 .65", "0 0 .25"), actions),
        "shortest": (sphere.replace(' sidesite="side"', ''), actions),
        "inside": (inside, actions),
        "lift_off": (base, actions + [1., 0.]),
        "mobile": (mobile, np.column_stack((.32*np.cos(4*t), actions))),
        "mixed": (base.replace('<site site="b"/>','<site site="b"/><pulley divisor="2"/><site site="side"/><site site="a"/>').replace('springlength=".54"', ''), actions),
    }
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for key, (model, commands) in cases.items():
            xml = folder/(key+".xml")
            xml.write_text(model)
            report[key] = compare(args.binary, folder, xml, commands, args.cuda)
            m = mj.MjModel.from_xml_path(str(xml))
            d = mj.MjData(m)
            counts = set()
            for u in commands:
                d.ctrl[:] = u
                mj.mj_step(m, d)
                counts.add(int(d.ten_wrapnum[0]))
            print(key, sorted(counts), flush=True)
            assert max(counts) >= 4
            if key == "lift_off":
                assert counts == {2, 4}
        for bad in [base.replace('geom="roller"', 'geom="bed"'),
                    base.replace('sidesite="side"', 'sidesite="absent"'),
                    base.replace('<site site="b"/>', ''),
                    base.replace('<spatial ', '<spatial armature="1" ')]:
            xml = folder/"bad.xml"
            xml.write_text(bad)
            proc = subprocess.run([args.binary, "mjcf", xml, folder/"bad.json"], capture_output=True)
            assert proc.returncode != 0
    args.output.write_text(json.dumps(report, indent=2))
    for k, r in report.items():
        assert max(v for key, v in r.items() if key != "steps") < 1e-8, k


if __name__ == "__main__":
    main()
