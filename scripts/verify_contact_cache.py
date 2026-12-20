"""Exercise the installed native CUDA contact cache and capacity fallbacks."""
import json
import sys
from pathlib import Path

import numpy as np
from embuddies import _native
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import box, fixture


def check(scene, control, ticks, worlds=5):
    scene["contact_response"] = dict(time_constant=.02, damping_ratio=1., cone="pyramid")
    cpu = ContactWorld(scene, worlds, workers=2)
    gpu = ContactWorld(scene, worlds, cuda=True)
    snap = gpu.snapshot()
    cmd = [control]*worlds
    expected = cpu.step(cmd, ticks)
    actual = gpu.step(cmd, ticks)
    gpu.restore(snap)
    gpu.step(cmd, ticks//2)
    assert actual == gpu.step(cmd, ticks-ticks//2)
    peak = 0.

    def compare(a, b):
        nonlocal peak
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for key in a:
                compare(a[key], b[key])
        elif isinstance(a, (list,tuple)):
            for u, v in zip(a, b, strict=True):
                compare(u, v)
        elif isinstance(a, float):
            assert np.isfinite(a) and np.isfinite(b)
            peak = max(peak, abs(a-b))
        else:
            assert a == b
    compare(actual, expected)
    assert peak < 1e-8, peak
    return dict(worlds=worlds, ticks=ticks, joints=len(control),
                hits=len(actual[0]["contacts"]), peak=peak, replay=True)


def props(count, stack=False, sphere=False):
    bodies = [box("base", [0,0,-.05], [3.,3.,.1])]
    for i in range(count):
        pos = [0. if stack else -.8+.18*i,0,.0499 + (.0999*i if stack else 0.)]
        part = box("item"+str(i), pos, [.1]*3, joint=dict(type="free"))
        if sphere:
            part["parts"] = [dict(kind="sphere",radius=.05,id="ball"+str(i),density=400)]
        part["velocity"] = [.01*(i+1),.02,0.]
        bodies.append(part)
    return dict(dt=.001, analytic_collisions=True, bodies=bodies)


def suite():
    assert not _native.HAS_MUJOCO
    cases = {}
    for n in (1, 2, 4, 5):
        cases[f"separate_{n}"] = check(props(n), [], 8)
        assert cases[f"separate_{n}"]["hits"] == n*4
    for n in (8,9):
        cases[f"spheres_{n}"] = check(props(n, sphere=True), [], 6)
        assert cases[f"spheres_{n}"]["hits"]==n
    cases["stack"] = check(props(3,stack=True), [], 10)
    assert cases["stack"]["hits"] > 4
    for n in (4, 5, 9, 12):
        scene = fixture(.8)
        # Extend the lifting carriage with independent moving axes. The
        # first two fingers still exert real contact impulses on the load.
        for j in range(n-3):
            scene["bodies"].append(box("drive"+str(j), [-.7,.1*j,.7],[.04]*3,
                parent="lift",joint=dict(type="slide",axis=[0,0,1],
                    kp=50.,damping=2.,range=[-.1,.1])))
        cases[f"robot_{n}"] = check(scene,[0.,.02,.02]+[.01]*(n-3),40)
        assert cases[f"robot_{n}"]["hits"]>4
    scene = fixture(.8)
    scene["bodies"][2]["joint"]["range"]=[0.,.3]
    cases["stop"] = check(scene,[-.03,.02,.02],8)
    assert cases["stop"]["hits"]>=4
    return cases


if __name__ == "__main__":
    result = suite()
    print("CACHE_OK",len(result),max(x["peak"] for x in result.values()))
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False))
