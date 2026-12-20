"""Hard-stop impulse transfer, isolated joints vs contact worlds.

The optional MuJoCo 3.3.1 reference supplies a generalized mass matrix.
It does not integrate the soft joint limit model.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from embuddies.contact import ContactWorld
from embuddies.dynamics import Articulations, mechanism

DT = .002
LIMIT = .003


def fixture(kind, mass, angle):
    bodies = []
    for k,m in enumerate((1.,mass)):
        axis = [math.cos(angle*k),math.sin(angle*k),0.]
        lim = LIMIT if k else .1
        joint = dict(type=kind,axis=axis,range=[-lim,lim],kp=0.,damping=0.)
        pose = dict(mass=m,com=[0.]*3,tensor=(m*np.eye(3)).tolist())
        part = dict(id=f"pad{k}",kind="sphere",radius=.001,density=500.)
        bodies.append(dict(id=f"link{k}",pos=[0.]*3,parts=[part],inertial=pose,
                           joint=joint,gravcomp=1.,parent="link0" if k else None))
    return dict(dt=DT,bodies=bodies,analytic_collisions=True)


def reference(kind, mass, angle):
    import mujoco as mj
    if mj.__version__!="3.3.1":
        raise RuntimeError(mj.__version__)
    xml=f"""<mujoco><worldbody><body>
    <inertial mass="1" diaginertia="1 1 1" pos="0 0 0"/>
    <joint type="{kind}" axis="1 0 0"/>
    <body><inertial mass="{mass}" diaginertia="{mass} {mass} {mass}" pos="0 0 0"/>
    <joint type="{kind}" axis="{math.cos(angle)} {math.sin(angle)} 0"/>
    </body></body></worldbody></mujoco>"""
    model=mj.MjModel.from_xml_string(xml)
    data=mj.MjData(model)
    data.qpos[1]=LIMIT
    mj.mj_forward(model,data)
    matrix=np.empty((2,2))
    mj.mj_fullM(model,matrix,data.qM)
    column=np.linalg.solve(matrix,[0.,1.])
    return matrix, (-column[0]/column[1])


def measure(kind,mass,angle,args):
    scene=fixture(kind,mass,angle)
    _,spec=mechanism(scene)
    speeds=[sign*s for sign in [-1.,1.] for s in [1.,2.,3.,6.,12.]]
    count=len(speeds)
    actions=[[0.,0.]]*count
    efforts=[[mass*math.cos(angle)*u/DT,mass*u/DT] for u in speeds]
    result={}
    for gpu in ([False] if args.cpu_only else [False,True]):
        device="cuda" if gpu else "cpu"
        batch=Articulations([spec]*count,3)
        if gpu:
            batch=batch.cuda()
        result[device]=batch.step(actions,1,efforts)
        if args.baseline:
            continue
        world=ContactWorld(scene,count=count,workers=3,cuda=gpu)
        start=world.snapshot()
        rows=world.step(actions,efforts=efforts)
        result[device+"_contacts"]=[(r["tick"],r["qpos"],r["qvel"]) for r in rows]
        for invalid in [efforts[:-1],efforts[:-1]+[[1.]],efforts[:-1]+[[float("nan"),1.]]]:
            try:
                world.step(actions,efforts=invalid)
            except (ValueError,RuntimeError):
                assert world.observe()==rows
            else:
                raise AssertionError("invalid effort was accepted")
        world.restore(start)
        assert world.step(actions,efforts=efforts)==rows

    ratio=mass*math.cos(angle)/(1.+mass)
    ref=None
    if args.reference:
        matrix,ref=reference(kind,mass,angle)
        assert abs(ref-ratio)<1e-12
    for i,u in enumerate(speeds):
        stop=min(DT,LIMIT/abs(u))
        v=ratio*u if stop<DT else 0.
        expect=[v*(DT-stop),u*stop,v,0. if stop<DT else u]
        measured={}
        for name,values in result.items():
            tick,q,dq=values[i]
            assert tick==1
            measured[name]=list(q)+list(dq)
        err=max(abs(x-y) for sample in measured.values() for x,y in zip(sample,expect))
        yield dict(kind=kind,mass=mass,angle=angle,speed=u,expected=expect,
                   measured=measured,ratio=ratio,mujoco_ratio=ref,error=err,ok=err<1e-9)



def blocked(args):
    """An opposed support must absorb the full distal momentum."""
    if args.baseline:
        return
    for sign in (-1.,1.):
        scene=fixture("slide",3.,0.)
        base,tool=scene["bodies"]
        tool["parts"][0]["pos"]=[0.,0.,.2]
        scene["bodies"].append(dict(id="wall",pos=[sign*.011,0.,0.],
            parts=[dict(id="block",kind="box",size=[.02,.02,.02],density=500.)]))
        for gpu in ([False] if args.cpu_only else [False,True]):
            w=ContactWorld(scene,count=3,workers=2,cuda=gpu)
            speeds=[1.5,3.,6.]
            steps=w.step([[0.,0.]]*3,efforts=[[sign*3*u/DT]*2 for u in speeds])
            for r,u in zip(steps,speeds):
                reaction=sum(c["impulse"][0] for c in r["contacts"])
                assert abs(reaction-sign*3*u)<1e-8,(reaction,u)
                assert max(map(abs,r["qvel"]))<1e-9
                assert abs(r["qpos"][0])<1e-10
    print("supported stops passed")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--cpu-only",action="store_true")
    cli.add_argument("--baseline",action="store_true",help="Older isolated joint backend only")
    cli.add_argument("--reference",action="store_true")
    args=cli.parse_args()
    blocked(args)
    results=[row for kind in ("slide","hinge") for mass in (.25,1.,3.,8.)
             for angle in (0.,.6,1.9) for row in measure(kind,mass,angle,args)]
    args.output.write_text(json.dumps(results,indent=2,allow_nan=False))
    bad=[r for r in results if not r["ok"]]
    print("limit cases",len(results),"failed",len(bad),"max error",max(r["error"] for r in results))
    if bad and not args.baseline:
        print(bad[0])
        raise SystemExit(1)


if __name__=="__main__":
    main()
