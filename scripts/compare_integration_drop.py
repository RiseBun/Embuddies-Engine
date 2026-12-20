"""Broad contact check for all supported time integration modes."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import mujoco as mj
from compare_mjcf import check


def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    assert mj.__version__ == "3.3.1"
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for mode in ["Euler", "implicitfast", "implicit", "RK4"]:
            xml = folder/(mode+".xml")
            xml.write_text(f"""<mujoco>
              <option integrator="{mode}" timestep=".001"/>
              <worldbody>
                <geom type="box" size=".5 .5 .02" pos="0 0 -.02"/>
                <body name="fall" pos="0 0 .145">
                  <freejoint/>
                  <geom type="sphere" size=".05" mass=".72"/>
                </body>
              </worldbody>
            </mujoco>""")
            report[mode] = check(args.binary, folder, xml, np.empty((600, 0)), args.cuda)
            print(mode, report[mode], flush=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
