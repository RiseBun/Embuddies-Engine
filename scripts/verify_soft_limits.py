"""Matched soft-limit drift, isolated and contact paths. No MuJoCo needed."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from verify_stops import Articulations, ContactWorld, fixture, mechanism

DT = 1.e-5
SPEEDS = [-12., -6., -3., -2., 2., 3., 6., 12.]


def scene_for(kind, mass, angle, tau, ratio=1.):
    scene = fixture(kind,mass,angle)
    scene["dt"] = DT
    scene["bodies"][1]["joint"]["limit_response"] = dict(
        time_constant=tau,damping_ratio=ratio)
    return scene


def run(scene, mass, angle, gpu, contacts, trace=False):
    n=len(SPEEDS)
    commands=[[0.,0.]]*n
    efforts=[[mass*math.cos(angle)*s/DT,mass*s/DT] for s in SPEEDS]
    if contacts:
        world=ContactWorld(scene,count=n,workers=2,cuda=gpu)
        batch=world._batch
    else:
        batch=Articulations([mechanism(scene)[1]]*n,2)
        if gpu:
            batch=batch.cuda()

    def step(count, force=None):
        raw=batch.step(commands,count,force)
        views=[r[0] for r in raw] if contacts else raw
        return np.array([q+v for tick,q,v in views])
    first=step(1,efforts)
    if trace:
        states=[first]+[step(1) for _ in range(199)]
        last=states[-1]
    else:
        states=[]
        last=step(199)
    if contacts:
        world.reset()
        batch=world._batch
        step(1,efforts)
        step(99)
        np.testing.assert_array_equal(step(100),last)
    return first,last,states


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cpu-only",action="store_true")
    args=parser.parse_args()
    results=[]
    for kind in ("slide","hinge"):
        for mass in (.25,1.,3.,8.):
            for angle in (0.,.6,1.9):
                for tau in (.02,.0002,.00004):
                    scene=scene_for(kind,mass,angle,tau)
                    trace=mass==3. and angle==0.
                    initial,cpu,states=run(scene,mass,angle,False,False,trace)
                    delta=0.
                    for gpu,contacts in [(False,True),(True,False),(True,True)]:
                        if gpu and args.cpu_only:
                            continue
                        first,out,_=run(scene,mass,angle,gpu,contacts)
                        delta=max(delta,float(np.max(np.abs(cpu-out))))
                        np.testing.assert_allclose(initial,first,atol=1e-11,rtol=0.)
                        np.testing.assert_allclose(cpu,out,atol=1e-8,rtol=0.)
                    for i,speed in enumerate(SPEEDS):
                        q0,q1,v0,v1=cpu[i]
                        p=(1+mass)*v0+mass*math.cos(angle)*v1
                        if abs(p-mass*math.cos(angle)*speed)>1.e-8:
                            raise RuntimeError("momentum drift")
                        results.append(dict(kind=kind,mass=mass,angle=angle,tau=tau,
                            speed=speed,initial=initial[i].tolist(),final=cpu[i].tolist(),
                            batch_max_delta=delta,trace=[s[i].tolist() for s in states] if speed==3 else []))
    print("native soft limits",len(results),max(r["batch_max_delta"] for r in results))
    args.output.write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
