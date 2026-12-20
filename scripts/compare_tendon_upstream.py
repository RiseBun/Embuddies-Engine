"""Check unmodified tendon models from the upstream 3.3.1 test tree."""
from pathlib import Path
import argparse
import json
import tempfile

import mujoco as mj
import numpy as np
from compare_mjcf import check

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    assert mj.__version__ == "3.3.1"
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        for key in ["tendon_springlength.xml", "core_smooth/ten_armature_0.xml",
                    "core_smooth/ten_armature_0_equiv.xml", "core_smooth/ten_armature_1.xml"]:
            xml = args.source/"test/engine/testdata"/key
            m = mj.MjModel.from_xml_path(str(xml))
            assert m.nu == 0 and m.ntendon == (0 if key.endswith("_equiv.xml") else 1)
            report[key] = check(args.binary,Path(tmp),xml,np.zeros((1000,m.nv)),args.cuda)
            print(key,report[key],flush=True)
        # Native inputs reserve passive scalar slots. MuJoCo packs actuators only.
        t = np.arange(700)*.001
        for key, slots in [("actuation/dampratio.xml", [0, 1, 2, 3]),
                           ("derivative/damped_actuators.xml", [2, 3])]:
            xml = args.source/"test/engine/testdata"/key
            u = np.zeros((len(t), 4))
            for j in slots:
                u[:, j] = .08*np.cos((3+j)*t)
            report[key] = check(args.binary, Path(tmp), xml, u, args.cuda, slots)
            print(key, report[key], flush=True)
    args.output.write_text(json.dumps(report,indent=2))
