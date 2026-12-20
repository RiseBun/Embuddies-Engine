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
        for key in ["tendon_springlength.xml","core_smooth/ten_armature_0.xml"]:
            xml = args.source/"test/engine/testdata"/key
            m = mj.MjModel.from_xml_path(str(xml))
            assert m.nu == 0 and m.ntendon == 1
            report[key] = check(args.binary,Path(tmp),xml,np.zeros((1000,m.nv)),args.cuda)
            print(key,report[key],flush=True)
    args.output.write_text(json.dumps(report,indent=2))
