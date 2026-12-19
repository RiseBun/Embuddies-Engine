"""Exercise the native wheel without geometry, simulation or ML frameworks."""
import sys
for module in ("mujoco","trimesh","scipy","manifold3d","coacd","bpy","torch"):
    sys.modules[module] = None

from pathlib import Path
import argparse
import importlib.metadata as md
import json
import os
import statistics
import time
import unittest

import numpy as np
from embuddies import _native
from embuddies.arm_import import import_arm
from embuddies.contact import ContactWorld
from embuddies.tabletop import tabletop, batch


def check(path, prior=None):
    assert not _native.HAS_MUJOCO
    for req in md.requires("embuddies-engine"):
        if ";" not in req:
            assert req.lower().split(">")[0].split("=")[0] in ("numpy","h5py","pillow"),req
    samples=[]
    for _ in range(9):
        t=time.perf_counter()
        scene=import_arm(path)
        samples.append(time.perf_counter()-t)
    report=dict(seconds=samples,median_warm_s=statistics.median(samples[1:]))
    def meshes(s):
        return {p["id"]:p for b in s["bodies"] for p in b["parts"] if p["kind"]=="mesh"}
    def volume(m):
        return _native.mesh_moments((m["vertices"],m["faces"]))[0]
    current=meshes(scene)
    assert current
    report.update(hulls=len(current),vertices=sum(len(m["vertices"]) for m in current.values()))
    if prior:
        previous=json.loads(Path(prior).read_bytes())
        old=meshes(previous["scene"])
        assert old.keys()==current.keys()
        delta=[]
        for k,m in current.items():
            assert sorted(m["vertices"])==sorted(old[k]["vertices"]),k
            delta.append(abs(volume(m)/volume(old[k])-1))
        assert max(delta)<1e-10
        for a,b in zip(scene["bodies"],previous["scene"]["bodies"],strict=True):
            for key in ("tensor","com","mass"):
                np.testing.assert_allclose(a["inertial"][key],b["inertial"][key],atol=1e-12,rtol=0)
        report.update(peak_relative_volume_delta=max(delta),
                      prior_median_warm_s=statistics.median(previous["seconds"][1:]))
    trace=batch([tabletop(scene,kind=k) for k in ("box","cylinder","sphere")],mode="adaptive")
    assert all(r["success"] for r in trace)
    report.update(lifts_m=[t["frames"][-1]["lift_m"] for t in trace])
    return report


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("output",type=Path)
    args.add_argument("--prior",type=Path)
    options=args.parse_args()
    r=check(Path(os.environ["EMB_PANDA_XML"]),options.prior)
    root=Path(__file__).resolve().parents[1]/"tests"
    suite=unittest.TestSuite()
    for name in ("test_native_assets.py","test_native_studio.py"):
        suite.addTests(unittest.defaultTestLoader.discover(str(root),name))
    assert suite.countTestCases()>=8
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    options.output.write_text(json.dumps(r,indent=2,allow_nan=False))
    print("NATIVE_ASSETS_OK",r)
