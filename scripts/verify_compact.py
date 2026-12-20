"""CUDA PPO transport regression. Run against the installed native wheel."""
import json
import statistics
import sys
import time
from pathlib import Path

from embuddies._native import RustPpo, RustPolicy, tracking_rollout
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import box, fixture


def rollback():
    # All 17 boxes hit the table around step 79, after several legal commits.
    objects=[box(f"load{i}",[i*.1-.8,0,.17],[.08]*3,joint=dict(type="free")) for i in range(17)]
    drive=box("axis",[0,0,.8],[.06]*3,joint=dict(type="hinge",axis=[0,0,1],
              range=[-1.,1.],kp=10,damping=.65,armature=.015))
    scene=dict(dt=.001,analytic_collisions=True,bodies=[box("table",[0,0,.05],[2,2,.1]),drive,*objects])
    ref=ContactWorld(scene,3,cuda=True)
    sim=ContactWorld(scene,3,cuda=True)
    initial=sim.observe()
    ref.step([[0.]]*3,60)
    trainer=RustPpo(1,3,12,9)
    for _ in range(2):
        try:
            tracking_rollout(sim._batch,trainer,[0.],[1.],[.4]*3,10,12,.3)
        except ValueError as exc:
            assert "64 simultaneous" in str(exc),exc
        else:
            raise AssertionError("overflow committed")
        assert initial==sim.observe()
    # No reset here. Check both a live GPU step and reuse of the same trainer.
    ref=ContactWorld(scene,3,cuda=True)
    assert sim.step([[.1]]*3,1)==ref.step([[.1]]*3,1)
    fresh=RustPpo(1,3,12,9)
    def retry(world,p):
        r=tracking_rollout(world._batch,p,[0.],[1.],[.4]*3,2,12,.3)
        return r,p.update(.003),p.checkpoint(),world.observe()
    assert retry(sim,trainer)==retry(ref,fresh)


def train_pair():
    from tempfile import TemporaryDirectory
    from embuddies.rust_ppo import run
    with TemporaryDirectory() as root:
        a,b=[run(Path(root,str(host)),worlds=17,updates=6,seed=11,contacts=True,
                 cuda_physics=True,curriculum=True,host_exchange=host) for host in (True,False)]
        for key in ("policy_sha256","before","after","loss","curriculum"):
            assert a[key]==b[key],key
        x,y=a["tracking_transfer"],b["tracking_transfer"]
        assert x["device_to_host_bytes_per_rollout"]==y["full_bytes_per_rollout"]
        assert y["device_to_host_bytes_per_rollout"]<x["device_to_host_bytes_per_rollout"]
        print("CUDA_TRAIN_MATCH",a["policy_sha256"],y,flush=True)


def benchmark(n,h=32):
    sim=ContactWorld(fixture(.8),n,cuda=True)
    start=sim.snapshot()
    policy=RustPolicy(RustPpo(3,n,h,7).checkpoint())
    args=([.1]*3,[.2]*3,[.2,-.4,-.4]*n,10,h,.0)
    samples=[[],[]]
    for i in range(8):
        pair=[]
        for compact in ([False,True] if i%2 else [True,False]):
            sim.restore(start)
            t=time.perf_counter()
            result=tracking_rollout(sim._batch,policy,*args,compact=compact)
            elapsed=time.perf_counter()-t
            read,frame=sim._batch.tracking_bytes
            assert read==(frame+8*6*n*(h-1) if compact else h*frame)
            if compact:
                reduced=read
            if i:
                samples[compact].append(elapsed*1000)
            terminal=sim.observe()
            assert terminal[0]["tick"]==10*h
            pair.append((result,terminal,sim.step([[0.,.01,.01]]*n,3)))
        assert pair[0]==pair[1],"rollout or continued state differs"
    a,b=map(statistics.median,samples)
    return dict(worlds=n,horizon=h,full_bytes=h*frame,compact_bytes=reduced,
                extra_vram_bytes=frame,ratio=h*frame/reduced,full_ms=a,compact_ms=b,speedup=a/b)


if __name__=="__main__":
    rollback()
    print("CUDA_ROLLBACK_OK",flush=True)
    train_pair()
    rows=[]
    for n in (1,17,128,512):
        rows.append(benchmark(n))
        print(rows[-1],flush=True)
    if len(sys.argv)>1:
        Path(sys.argv[1]).write_text(json.dumps(rows,indent=2))
