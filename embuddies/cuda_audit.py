"""Exercise native GPU dynamics against the independent Rust CPU solver."""
import argparse
import json
import os
import time
from pathlib import Path
from statistics import median
import numpy as np
from .arm_import import import_arm
from .dynamics import mechanism, Articulations
from .robot import chain


def parity(models, count, seed):
    rng=np.random.default_rng(seed)
    ids=np.arange(count)%len(models)
    cpu=Articulations([models[i] for i in ids],4)
    gpu=Articulations(models,1).cuda(indices=ids.tolist())
    initial=cpu.observe()
    assert gpu.observe()==initial
    n=len(initial[0][1])
    home=np.array([o[1] for o in initial])
    peak=np.zeros(2)
    for i in range(50):
        u=home+rng.uniform(-.22,.22,(count,n))
        effort=rng.normal(0,.1,(count,n))
        expected=cpu.step(u,10,effort)
        actual=gpu.step(u,10,effort)
        assert all(row[0]==10*(i+1) for row in actual)
        x,y=[np.array([r[1:] for r in rows]) for rows in (actual,expected)]
        peak=np.maximum(peak,np.max(abs(x-y),axis=(0,2)))
        np.testing.assert_allclose(x,y,rtol=0,atol=1e-8)
    for bad in (u[:-1],np.full_like(u,np.nan),u[:,:-1]):
        try:
            gpu.step(bad,10)
        except ValueError:
            pass
        else:
            raise RuntimeError("accepted invalid CUDA batch")
        assert gpu.observe()==actual
    assert gpu.reset()==initial
    packed=np.stack((u,effort),axis=1).astype("<f8")
    data=gpu.step_bytes(packed.tobytes(),10)
    gpu.reset()
    np.testing.assert_array_equal(np.frombuffer(data,"<f8").reshape(packed.shape),
                                  [r[1:] for r in gpu.step(u,10,effort)])
    return dict(device=gpu.device,joints=n,worlds=count,steps=500,
                peak_q=peak[0],peak_velocity=peak[1])


def throughput(n,joints,seed):
    rng=np.random.default_rng(seed)
    spec=mechanism(chain(joints))[1]
    cpu=Articulations([spec]*n,4)
    gpu=cpu.cuda()
    u=rng.uniform(-.25,.25,(n,joints))
    actions=u.tolist()
    data=np.stack((u,np.zeros_like(u)),axis=1).astype("<f8").tobytes()

    def rate(step):
        step()
        times=[]
        for _ in range(3):
            t=time.perf_counter()
            for _ in range(8):
                step()
            times.append(time.perf_counter()-t)
        return round(n*80/median(times))

    a=rate(lambda:cpu.step(actions,10))
    b=rate(lambda:gpu.step(actions,10))
    packed=rate(lambda:gpu.step_bytes(data,10))
    return dict(worlds=n,joints=joints,cpu4=a,cuda=b,cuda_packed=packed,
                same_api_ratio=round(b/a,3))


def audit(xml=None):
    mixed=chain(4)
    mixed["bodies"][2]["joint"].update(type="slide",axis=[0,0,1],kp=120)
    cases=[([chain(3,x) for x in (.11,.14,.19)],129),([mixed],65),([chain(12)],17)]
    if xml:
        cases.append(([import_arm(xml)],67))
    checks=[parity([mechanism(s)[1] for s in group],n,789+i) for i,(group,n) in enumerate(cases)]
    rates=[throughput(n,joints,474) for n in (256,4096) for joints in (3,6)]
    return dict(contacts=False,checks=checks,world_steps_per_second=rates)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    report=audit(os.getenv("EMB_PANDA_XML"))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report))
