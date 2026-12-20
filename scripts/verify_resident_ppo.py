"""Matched resident vs staged GPU updates. No external training framework."""
from pathlib import Path
import json
import sys
import time
from tempfile import TemporaryDirectory

for lib in ("mujoco", "bpy", "torch", "warp", "isaaclab"):
    sys.modules[lib] = None

import numpy as np
from embuddies._native import CudaPpo, RustPpo, actor_rollout
from embuddies.dynamics import CudaReach
from embuddies.contact import ContactReach, ContactWorld
from embuddies.cuda_contact_audit import box
from embuddies.robot import chain


def rollback():
    loads = [box(f"load{i}", [i*.1-.8, 0, .17], [.08]*3, joint=dict(type="free"))
             for i in range(17)]
    axis = box("axis", [0,0,.8], [.06]*3, joint=dict(type="hinge", axis=[0,0,1],
               range=[-1.,1.], kp=10, damping=.65, armature=.015))
    scene = dict(dt=.001, analytic_collisions=True,
                 bodies=[box("table", [0,0,.05], [2,2,.1]), axis, *loads])
    env = ContactWorld(scene, 3, cuda=True)
    clean = ContactWorld(scene, 3, cuda=True)
    trainer = CudaPpo(env._batch, 12, 9)
    other = CudaPpo(clean._batch, 12, 9)
    try:
        CudaPpo(env._batch, 12, 7)
        raise AssertionError("second writer accepted")
    except ValueError as exc:
        assert "live CUDA trainer" in str(exc)
    def attempt(model, steps):
        return model.train([0.], [1.], [.4]*3, steps, .3, .003)
    for _ in range(2):
        initial = env.observe()
        policy = trainer.checkpoint()
        try:
            attempt(trainer, 10)
            raise AssertionError("accepted contact overflow")
        except ValueError as exc:
            assert "overflow" in str(exc), exc
        assert policy == trainer.checkpoint() and env.observe() == initial
        assert attempt(trainer, 2) == attempt(other, 2)
        assert trainer.checkpoint() == other.checkpoint() and env.observe() == clean.observe()
        env.reset()
        clean.reset()
    # Uninterrupted isolated episodes share the same start even when the
    # optimizer bank, exploration noise and sample order change.
    initial=env.observe()
    for _ in range(3):
        row=trainer.train([0.],[1.],[.4]*3,2,.3,.003,isolated=True)
        assert row[:4]==attempt(other,2)[:4]
        assert trainer.checkpoint()==other.checkpoint() and env.observe()==initial
        clean.reset()


def check(path, d, n, h, contacts, timed):
    path.write_text(json.dumps(chain(d,.15)))
    env = ContactReach([path]*n,cuda=True) if contacts else CudaReach([path]*n)
    batch = env.batch._batch if contacts else env.batch
    draws = np.random.default_rng(42)
    samples = [[], []]
    peak = 0.
    for repeat in range(6 if timed else 1):
        a = RustPpo(d,n,h,33+repeat)
        b = CudaPpo(batch,h,33+repeat)
        assert a.checkpoint() == b.checkpoint()
        weights = 2*((3*d+1)*64+65*64)+65*(d+1)
        for epoch in range(1 if timed else 3):
            goals = draws.uniform(-.7,.7,(n,d))
            drive = None if timed else (draws.uniform(.8,1.2,n*d).tolist(),
                                        draws.uniform(-.15,.15,n*d).tolist())
            args = ([0.]*d,[1.]*d,goals.ravel().tolist(),10)
            pair = []
            for resident in ([0,1] if repeat%2 else [1,0]):
                env.reset(goals)
                if resident and not timed:
                    initial = batch.observe()
                t = time.perf_counter()
                if resident:
                    reward, tail, pos, loss, up, down = b.train(*args,.22,.003,drive,isolated=True)
                else:
                    reward, tail, pos, upload, download, _ = actor_rollout(
                        batch,a,*args,h,.22,drive)
                    loss = a.update_cuda(batch,.003)
                elapsed = (time.perf_counter()-t)*1000
                if resident and not timed:
                    assert batch.observe() == initial
                if repeat or not timed:
                    samples[resident].append(elapsed)
                policy = (b if resident else a).checkpoint()
                pair.append((bytes(tail), np.r_[reward,pos,loss,np.frombuffer(policy[9:],"<f8")]))
            assert pair[0][0] == pair[1][0]
            left, right = pair[0][1], pair[1][1]
            peak = max(peak,float(np.max(np.abs(left-right))))
            np.testing.assert_allclose(left,right,rtol=2e-7,atol=2e-8)
        del b
    # Explicit copy sizes of RustPpo.update_cuda, including optimizer and stats.
    staged = upload+download+8*(2*(4+3*weights)+n*h*(4*d+7))
    assert up == 8*(2*d+3*n*d)+16*n*h
    assert down == 8*(n*(6+d)+260)
    assert up+down < staged
    env.close()
    med = np.median(samples,axis=1)
    return dict(joints=d,worlds=n,contacts=contacts,horizon=h,max_delta=peak,
                samples_ms=samples,median_ms=med.tolist(),ratio=float(med[0]/med[1]),
                staged_bytes=staged,resident_bytes=up+down,upload=up,download=down)


if __name__ == "__main__":
    rollback()
    print("RESIDENT_ROLLBACK_OK",flush=True)
    with TemporaryDirectory() as tmp:
        path = Path(tmp,"robot.json")
        checks = [check(path,*args,False) for args in [
            (1,1,5,False),(3,19,15,True),(12,129,5,False),(4,33,8,False)]]
        print("RESIDENT_PARITY_OK",[x["max_delta"] for x in checks],flush=True)
        timing = []
        for n,c in [(128,True),(1024,False),(4096,False)]:
            row = check(path,3,n,32,c,True)
            print({k:v for k,v in row.items() if k!="samples_ms"},flush=True)
            timing.append(row)
        Path(sys.argv[1]).write_text(json.dumps(dict(checks=checks,timing=timing),indent=2))
