"""Inertia-box fluid forces on articulated links and free bodies."""
import argparse
import json
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np

from compare_mjcf import check, ROOT
from compare_tendons import compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    assert mj.__version__ == "3.3.1"
    report = {}
    template = (ROOT/"examples/wind.xml").read_text()
    t = np.arange(700)*.001
    actions = np.column_stack((.11*np.cos(t*7), .08*np.sin(t*9)))
    free = template.split("<worldbody>")[0]+"""<worldbody>
    <body name="parcel" pos="0 0 2" euler="30 25 48">
      <freejoint/>
      <geom type="box" size=".12 .04 .09" mass=".24"/>
    </body></worldbody></mujoco>"""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for mode in ("Euler", "implicitfast", "implicit", "RK4"):
            for name, xml, u, test in [
                ("wing", template, actions, compare),
                ("parcel", free, np.empty((700, 0)), check),
            ]:
                key = name+"_"+mode
                file = root/(key+".xml")
                file.write_text(xml.replace("implicitfast", mode))
                report[key] = test(args.binary, root, file, u, args.cuda)
                if name == "parcel":
                    print(key, report[key], flush=True)
    args.output.write_text(json.dumps(report, indent=2))
    for name, row in report.items():
        assert max(v for k, v in row.items() if k not in ("steps", "warnings")) < 1e-8, name


if __name__ == "__main__":
    main()
