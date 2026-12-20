"""Test closed mesh inertia, frame transforms and CPU/CUDA rollout parity."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np

from compare_tendons import ROOT, compare


def properties(exe, folder, xml):
    m = mj.MjModel.from_xml_path(str(xml))
    scene = folder/(xml.stem+"-import.json")
    subprocess.run([exe, "mjcf", xml, scene], check=True)
    body = json.loads(scene.read_text())["bodies"][0]
    raw = folder/"body.json"
    raw.write_text(json.dumps(body))
    actual = json.loads(subprocess.check_output([exe, "mass", raw]))
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, m.body_iquat[1])
    r = rotation.reshape(3, 3)
    inertia = r @ np.diag(m.body_inertia[1]) @ r.T
    return dict(mass=abs(actual["mass_kg"]-m.body_mass[1]),
                com=float(abs(actual["center_m"]-m.body_ipos[1]).max()),
                tensor=float(abs(actual["inertia_kg_m2"]-inertia).max()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    assert mj.__version__ == "3.3.1"
    t = np.arange(700)*.001
    u = np.column_stack((.55*np.cos(9*t), .35*np.sin(13*t)))
    template = (ROOT/"examples/channel.xml").read_text()
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        modes = {key: template.replace('"exact"', '"'+key+'"')
                 for key in ["exact", "legacy", "convex", "shell"]}
        modes["hull"] = template.split('face="')[0] + '/>\n  </asset>' + template.split('</asset>')[1]
        modes["reference"] = template.replace('scale="', 'refpos=".25 .5 .75" refquat="1 0 0 1" scale="')
        # Inline exact faces are supplied in post-transform winding order.
        prefix, rest = template.split('face="')
        faces, suffix = rest.split('"', 1)
        reverse = np.fromstring(faces, dtype=int, sep=" ").reshape(-1, 3)[:, [0, 2, 1]]
        mirrored = prefix + 'face="' + ' '.join(map(str, reverse.flat)) + '"' + suffix
        modes["mirror"] = mirrored.replace('scale=".04', 'scale="-.04').replace('density="240"', 'mass=".45"')
        for name, text in modes.items():
            xml = folder/(name+".xml")
            xml.write_text(text)
            values = properties(args.binary, folder, xml)
            print(name, values, flush=True)
            values.update(compare(args.binary, folder, xml, u, args.cuda))
            report[name] = values
    args.output.write_text(json.dumps(report, indent=2))
    for key, values in report.items():
        for name, value in values.items():
            if name != "steps":
                assert value < 1e-9, (key, name, value)


if __name__ == "__main__":
    main()
