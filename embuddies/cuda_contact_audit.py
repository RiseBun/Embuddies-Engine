"""Paired CPU/CUDA contact regression. Requires an actual CUDA device."""
from pathlib import Path
import json
import sys
import time
import numpy as np
from .contact import ContactWorld


def box(name, xyz, size, **kwargs):
    part = dict(id=name+"_shape",kind="box",size=size,density=500,friction=.8)
    return dict(id=name,pos=xyz,parts=[part],**kwargs)


def fixture(mu):
    table = box("table",[0,0,.05],[1,1,.1])
    obj = box("payload",[0,0,.14],[.06,.06,.08],joint=dict(type="free"))
    obj["parts"][0]["friction"] = mu
    bodies = [table,obj]
    for name,side in [("lift",0),("left",-1),("right",1)]:
        arm = box(name,[0,0,.3],[.02,.05,.06],gravcomp=1,
                  joint=dict(type="slide",axis=[-side,0,0] if side else [0,0,1],
                             range=[-.1,.3],armature=.17,damping=40,kp=2000))
        if side:
            arm.update(parent="lift",pos=[side*.055,0,-.16])
        bodies.append(arm)
    return dict(dt=.001,analytic_collisions=True,bodies=bodies)


def grasp(mu,count):
    scene=fixture(mu)
    cpu=ContactWorld(scene,2)
    gpu=ContactWorld(scene,count,cuda=True)
    start=gpu.snapshot()
    closed=[0,.019,.019]
    opened=[0,0,0]
    a=cpu.step([closed,opened],200)
    b=gpu.step([closed,opened]*(count//2),200)
    snap=gpu.snapshot()
    peak=force=0.
    begin=time.perf_counter()
    for i in range(1,51):
        actions=[[i*.002,.019,.019],opened]
        a=cpu.step(actions,10)
        b=gpu.step(actions*(count//2),10)
        for x,y in zip(a,b[:2]):
            for field in ("pos","quat","velocity","omega"):
                diff=np.subtract(x["bodies"]["payload"][field],y["bodies"]["payload"][field])
                peak=max(peak,float(abs(diff).max()))
            for field in ("qpos","qvel"):
                peak=max(peak,float(abs(np.subtract(x[field],y[field])).max()))
            def total(r):
                return sum((np.array(c["force"]) for c in r["contacts"]),np.zeros(3))
            force=max(force,float(np.max(abs(total(x)-total(y)))))
    elapsed=time.perf_counter()-begin
    heights=[row["bodies"]["payload"]["pos"][2] for row in b]
    assert all(row==b[j%2] for j,row in enumerate(b))
    assert abs(heights[0]-(.23638 if mu else .14))<.002 and abs(heights[1]-.14)<.001
    assert peak<1e-7 and force<1e-5,(peak,force)
    gpu.restore(snap)
    replay=gpu.step([opened]*count,32)
    gpu.restore(snap)
    assert replay==gpu.step([opened]*count,32)
    gpu.restore(start)
    assert gpu.observe()==gpu.reset()
    return dict(device=gpu.device,friction=mu,worlds=count,steps=700,
                closed_z=heights[0],open_z=heights[1],peak_state_error=peak,
                peak_summed_force_error_N=force,paired_lift_seconds=elapsed)


def passive():
    bench=box("table",[0,0,.05],[2,2,.1])
    body=box("load",[0,0,.25],[.08,.05,.03],joint=dict(type="free"))
    body["parts"]+=[dict(id="toe",kind="sphere",radius=.02,pos=[0,0,-.032],density=500)]
    body["quat"]=[.98,0,0,.2]
    other=dict(id="ball",pos=[.24,0,.3],joint=dict(type="free"),
               parts=[dict(id="sphere",kind="sphere",radius=.025,density=500)])
    scene=dict(dt=.001,analytic_collisions=True,bodies=[bench,body,other],
               contact_response=dict(stiffness=8000,damping=24))
    a,b=[ContactWorld(scene,cuda=g) for g in (False,True)]
    for n in [100,100,300]:
        x,y=[w.step([[]],n)[0] for w in (a,b)]
        for key in ("ball","load"):
            np.testing.assert_allclose(x["bodies"][key]["pos"],y["bodies"][key]["pos"],atol=1e-8,rtol=0)
    assert len(y["contacts"])==2
    assert abs(y["bodies"]["ball"]["pos"][2]-.125)<.001
    return y["bodies"]


def overflow():
    objects=[box(f"load{i}",[i*.12-.48,0,.17],[.08]*3,joint=dict(type="free")) for i in range(9)]
    scene=dict(dt=.001,analytic_collisions=True,bodies=[box("table",[0,0,.05],[2,2,.1]),*objects])
    world=ContactWorld(scene,3,cuda=True)
    initial=world.observe()
    try:
        world.step([[]]*3,128)
    except RuntimeError as exc:
        assert "32 simultaneous" in str(exc)
    else:
        raise AssertionError("manifold overflow committed")
    assert initial==world.observe()
    assert world.step([[]]*3,1)[0]["tick"]==1
    return True


if __name__=="__main__":
    report=dict(passive=passive(),overflow_rollback=overflow(),grasp=[grasp(.8,1024),grasp(0.,66)])
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("CUDA_CONTACT_OK",report["grasp"])
