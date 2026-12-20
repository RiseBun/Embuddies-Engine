"""Native PTX actor/critic tests. Compare the same CUDA simulator in both paths."""
import json
from pathlib import Path
import sys
import time
import statistics
from tempfile import TemporaryDirectory

for lib in ("torch","mujoco","isaaclab","bpy","warp"):
    sys.modules[lib]=None
import numpy as np
from embuddies import _native
from embuddies._native import RustPpo, RustPolicy, actor_rollout, tracking_rollout
from embuddies.robot import chain
from embuddies.contact import ContactWorld
from embuddies.dynamics import CudaReach
from embuddies.cuda_contact_audit import fixture, box
from embuddies.rust_ppo import run


def parity(root,d,n,contact):
    h=8
    if contact:
        sim=ContactWorld(fixture(.8),n,cuda=True)
        batch=sim._batch
        center,scale=[.1]*3,[.2]*3
    else:
        file=root/f"robot{d}.json"
        file.write_text(json.dumps(chain(d,.12)))
        sim=CudaReach([file]*n)
        batch=sim.batch
        center,scale=[0.]*d,[1.]*d
    rng=np.random.default_rng(431)
    goals=rng.uniform(-.8,.8,n*d).tolist()
    drive=(rng.uniform(.75,1.3,n*d).tolist(),rng.uniform(-.2,.2,n*d).tolist())
    args=(center,scale,goals,3,h,.27,drive)
    peak=0.
    for train in (False,True):
        results=[]
        for gpu in (False,True):
            if contact:
                sim.reset()
            else:
                batch.reset()
            p=RustPpo(d,n,h,1234)
            policy=RustPolicy(p.checkpoint())
            model=p if train else policy
            if gpu:
                out=actor_rollout(batch,model,*args,audit=True)
                data=np.array(out[-1]).reshape(h+1,n,5*d+3)
                x=data[:-1,:,:3*d].flatten().tolist()
                mu=data[:-1,:,3*d:4*d].flatten()
                err=np.max(np.abs(np.tanh(mu)-policy.predict(x)))
                peak=max(peak,float(err))
                assert err<1e-11,err
                if train:
                    # Independent f64 forward pass from raw critic checkpoint.
                    w=np.array(p.critic_weights())
                    z=np.reshape(x,(-1,3*d))
                    for size in (64,64,1):
                        length=(z.shape[1]+1)*size
                        layer=w[:length].reshape(size,-1)
                        z=z@layer[:,:-1].T+layer[:,-1]
                        if size!=1:
                            z=np.tanh(z)
                        w=w[length:]
                    np.testing.assert_allclose(z.ravel(),data[:-1,:,5*d].ravel(),rtol=0,atol=1e-11)
                else:
                    if contact:
                        sim.reset()
                    else:
                        batch.reset()
                    reduced=actor_rollout(batch,model,*args)
                    assert reduced[1:3]==out[1:3] and not reduced[-1]
                    assert reduced[4]<out[4]
                    assert abs(reduced[0]-out[0])<1e-10
            else:
                out=tracking_rollout(batch,model,*args)
            obs=batch.observe()
            qv=[v[0][1:] if contact else v[1:] for v in obs]
            stats=p.update(.003) if train else []
            after=np.frombuffer(p.checkpoint()[9:],"<f8")
            results.append((bytes(out[1]), np.r_[out[0],out[2],np.ravel(qv),stats,after]))
        a,b=results
        assert a[0]==b[0]
        np.testing.assert_allclose(a[1],b[1],rtol=1e-8,atol=1e-9)
    return dict(dof=d,worlds=n,contacts=contact,max_action_delta=peak)


def rollback():
    blocks=[box(f"load{i}",[i*.1-.8,0,.17],[.08]*3,joint=dict(type="free")) for i in range(17)]
    drive=box("axis",[0,0,.8],[.06]*3,joint=dict(type="hinge",axis=[0,0,1],
              range=[-1.,1.],kp=10,damping=.65,armature=.015))
    scene=dict(dt=.001,analytic_collisions=True,bodies=[box("table",[0,0,.05],[2,2,.1]),drive,*blocks])
    sim=ContactWorld(scene,3,cuda=True)
    initial=sim.observe()
    trainer=RustPpo(1,3,12,9)
    for _ in range(2):
        try:
            actor_rollout(sim._batch,trainer,[0.],[1.],[.4]*3,10,12,.3)
        except ValueError as exc:
            assert "overflow" in str(exc),exc
        else:
            raise AssertionError("overflow committed")
        assert initial==sim.observe()
    clean=ContactWorld(scene,3,cuda=True)
    def retry(world,p):
        r=actor_rollout(world._batch,p,[0.],[1.],[.4]*3,2,12,.3)
        return r,p.update(.003),p.checkpoint(),world.observe()
    assert retry(sim,trainer)==retry(clean,RustPpo(1,3,12,9))


def benchmark(root,n):
    h=32
    scene=root/"bench.json"
    scene.write_text(json.dumps(chain(3,.15)))
    batch=CudaReach([scene]*n).batch
    pi=RustPolicy(RustPpo(3,n,h,11).checkpoint())
    args=([0.]*3,[1.]*3,[.1,-.2,.3]*n,10,h,0.)
    times=[[],[]]
    for k in range(6):
        results=[]
        for gpu in ([True,False] if k%2 else [False,True]):
            batch.reset()
            start=time.perf_counter()
            out=(actor_rollout if gpu else tracking_rollout)(batch,pi,*args)
            elapsed=(time.perf_counter()-start)*1000
            if k:
                times[gpu].append(elapsed)
            results.append(np.r_[out[0],out[2]])
            if gpu:
                upload,download=out[3:5]
        np.testing.assert_allclose(*results,rtol=1e-7,atol=1e-7)
    cpu,gpu=map(statistics.median,times)
    return dict(worlds=n,cpu_actor_ms=cpu,gpu_actor_ms=gpu,ratio=cpu/gpu,
                upload=upload,download=download)


if __name__=="__main__":
    assert not _native.HAS_MUJOCO
    folder=Path(sys.argv[1])
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        rollback()
        print("ACTOR_ROLLBACK_OK",flush=True)
        checks=[parity(root,d,n,c) for d,n,c in [(1,1,False),(3,17,True),(12,33,False),(4,129,False)]]
        print("ACTOR_PARITY_OK",checks,flush=True)
        speed=[benchmark(root,n) for n in [1,128,1024,4096]]
        print("ACTOR_TIMING",speed,flush=True)
    train=run(folder/"train",worlds=16,updates=240,contacts=True,cuda_physics=True,device="cuda",seed=7)
    assert train["after"]["mae"]<train["before"]["mae"]
    assert train["optimizer_device"]==train["policy_device"]=="cuda" and train["exchange"]=="horizon"
    assert train["tracking_transfer"]["mode"]=="cuda_resident_ppo"
    (folder/"summary.json").write_text(json.dumps(dict(checks=checks,speed=speed,train=train),indent=2))
    print("ACTOR_OK",train["before"],train["after"])
