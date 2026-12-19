"""Standalone CPU/CUDA broad-phase, multi-contact and rollback audit."""
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

for name in ("mujoco","bpy","warp","isaaclab"):
    sys.modules[name] = None
from embuddies import _native
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import box


def field(n, ids):
    bodies = []
    for i in range(n):
        x, y = (i % 32)*.08, (i // 32)*.08
        if i in ids:
            bodies.append(dict(id=f"ball{i}", joint=dict(type="free"),
                pos=[x,y,.01999],parts=[dict(id=f"s{i}",kind="sphere",radius=.02)]))
        else:
            bodies.append(box(f"b{i}",[x,y,.4],[.04,.04,.04]))
    # Put the static floor at an interior index to exercise both orderings.
    bodies[n//2] = box("floor",[1.24,.6,-.02],[3.,2.,.04])
    return dict(dt=.001,bodies=bodies)


def many():
    ids = [0,1,62,63,64,65,126,127,128,191,192,255,257,319,320,383,384,447,448,510,511]
    results=[]
    for n, count in [(32,64),(128,32),(512,16)]:
        active=[k for k in ids if k<n and k!=n//2]
        scene=field(n,active)
        cpu=ContactWorld(scene)
        gpu=ContactWorld(scene,count,cuda=True)
        snap=gpu.snapshot()
        actions=[[]]*count
        ref=cpu.step([[]],32)[0]
        assert len(ref["contacts"])==len(active)
        def verify(rows):
            peak=0
            for row in rows:
                assert row["tick"]==32
                for name,body in row["bodies"].items():
                    for key in body:
                        peak=max(peak,float(np.max(np.abs(np.subtract(body[key],ref["bodies"][name][key])))))
                for a,b in zip(row["contacts"],ref["contacts"],strict=True):
                    assert a["a"]==b["a"] and a["b"]==b["b"]
                    for key in ("depth","normal","impulse","point"):
                        peak=max(peak,float(np.max(np.abs(np.subtract(a[key],b[key])))))
            assert peak<1e-8,peak
            return peak
        first=gpu.step(actions,32)
        error=verify(first)
        times=[]
        for _ in range(3):
            gpu.restore(snap)
            start=perf_counter()
            rows=gpu.step(actions,32)
            times.append(perf_counter()-start)
            assert rows==first
        size=gpu.cuda_scratch_bytes
        assert size==count*(96*1024+704*n)
        results.append(dict(colliders=n,worlds=count,points=len(active),peak_delta=error,
            workspace_bytes_per_world=size//count,elapsed_s=times,device=gpu.device))
    return results


def gate():
    # Move a compound plate laterally before a falling body reaches it.
    # The two branches have identical geometry, with different motor commands.
    plate = dict(id="gate",pos=[0,0,.16],gravcomp=1,
                 joint=dict(type="slide",axis=[1,0,0],range=[-.15,.15],
                            armature=.2,damping=100,kp=2400),
                 parts=[dict(id="ring",kind="difference",density=120,operands=[
                     dict(kind="box",size=[.36,.22,.03]),
                     dict(kind="cylinder",radius=.05,height=.1,sectors=48)])])
    ball = dict(id="ball",pos=[0,0,.48],joint=dict(type="free"),
                parts=[dict(id="sphere",kind="sphere",radius=.02)])
    scene=dict(dt=.001,bodies=[box("floor",[0,0,-.02],[1,1,.04]),plate,ball])
    cpu=ContactWorld(scene,2)
    gpu=ContactWorld(scene,16,cuda=True)
    u=[[0.],[.10]]
    peak=0.
    for _ in range(16):
        a=cpu.step(u,32)
        b=gpu.step(u*8,32)
        for i,row in enumerate(b):
            ref=a[i%2]
            for x,y in [(row["qpos"],ref["qpos"]),(row["bodies"]["ball"]["pos"],ref["bodies"]["ball"]["pos"])]:
                peak=max(peak,float(np.max(np.abs(np.subtract(x,y)))))
    z=[r["bodies"]["ball"]["pos"][2] for r in b[:2]]
    assert peak<1e-7 and z[0]<.021 and z[1]>.19,(peak,z)
    return dict(colliders=50,worlds=16,ticks=512,peak=peak,final_z=z)


def capacity():
    for n in (64,65):
        scene=field(144,range(n))
        w=ContactWorld(scene,2,cuda=True)
        before=w.observe()
        if n==64:
            assert all(len(r["contacts"])==64 for r in w.step([[],[]]))
        else:
            try:
                w.step([[],[]])
                raise AssertionError("expected capacity failure")
            except RuntimeError as e:
                assert "contact" in str(e),e
            assert before==w.observe()


if __name__=="__main__":
    assert not _native.HAS_MUJOCO
    rows=many()
    capacity()
    Path(sys.argv[1]).write_text(json.dumps(dict(rows=rows,rollback=True,moving_gate=gate()),indent=2))
    print("BROADPHASE_OK",rows)
