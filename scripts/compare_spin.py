"""Free rotation of asymmetric solids, comparing a native wheel to MuJoCo RK4.

Pass --baseline only when recording the preceding, explicit rotation update.
"""
from pathlib import Path
import argparse
import json
import math

import mujoco as mj
import numpy as np

from embuddies.contact import ContactWorld
from embuddies.dynamics import properties


def rotation(q):
    a = np.empty(9)
    mj.mju_quat2Mat(a, np.asarray(q, dtype=float))
    return a.reshape(3, 3)


def reference(mass, center, inertia, q, omega):
    def fmt(x):
        return " ".join(map(str,x))
    t = np.asarray(inertia)
    upper = t[[0,1,2,0,0,1],[0,1,2,1,2,2]]
    xml = f"""<mujoco><option gravity="0 0 0" timestep="0.00005" integrator="RK4"/>
    <worldbody><body><freejoint/><inertial pos="{fmt(center)}" mass="{mass}"
    fullinertia="{fmt(upper)}"/></body></worldbody></mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    d.qpos[3:] = q
    d.qvel[3:] = rotation(q).T @ omega
    d.qvel[:3] = -np.cross(omega, rotation(q) @ center)
    states = []
    for _ in range(10):
        mj.mj_step(m,d,nstep=2000)
        states.append(d.qpos[3:].copy())
    return states


def trial(parts, q, omega, dt, target, gpu):
    m,c,t = properties(parts)
    r = rotation(q)
    com = r @ c
    angular = r @ t @ r.T @ omega
    energy = angular @ omega/2
    scene = dict(dt=dt, analytic_collisions=True,
                 bodies=[dict(id="top", parts=parts, joint={"type":"free"},
                              quat=q,omega=omega)])
    world = ContactWorld(scene, count=2, cuda=gpu)
    snap = world.snapshot()
    steps = round(.1/dt)
    states = []
    for i, expected in enumerate(target):
        a,b = world.step([[],[]],steps)
        assert a==b and not a["contacts"]
        body = a["bodies"]["top"]
        orientation = np.array(body["quat"])
        r = rotation(orientation)
        w = np.array(body["omega"])
        p = r @ t @ r.T @ w
        err = min(np.linalg.norm(orientation-expected),np.linalg.norm(orientation+expected))
        drift = np.asarray(body["pos"])+r@c-com
        n = (i+1)*steps
        drift[2] += 9.81*dt*dt*n*(n+1)/2
        states.append(dict(t=(i+1)/10, energy=abs(w@p/2-energy)/energy,
                           momentum=np.linalg.norm(p-angular)/np.linalg.norm(angular),
                           center_m=np.linalg.norm(drift), angle_rad=4*math.asin(min(1.,err/2)),
                           state=body["pos"]+body["quat"]+body["omega"]))
    world.restore(snap)
    # Change dispatch boundaries while staying under the 512-step CUDA limit.
    for _ in range(5):
        replay=world.step([[],[]],steps*2)
    assert replay[0]==a
    return states


def suite(gpu):
    assert mj.__version__=="3.3.1"
    shapes = dict(
        eccentric=[dict(kind="box",size=[.25,.12,.05],id="bar",density=400),
                   dict(kind="sphere",radius=.04,id="cap",density=3900,pos=[.16,.05,0])],
        block=[dict(kind="box",size=[.18,.14,.09],id="brick")],
        cylinder=[dict(kind="cylinder",id="cyl",radius=.035,height=.18)])
    rows=[]
    for label,parts in shapes.items():
        for q,w in [([1.,0.,0.,0.],[9.,11.,7.]),([.5,-.5,.5,.5],[-4.,7.,13.])]:
            target = reference(*properties(parts),q,w)
            for dt in (.002,.001,.0005):
                data=trial(parts,q,w,dt,target,False)
                parity=None
                if gpu:
                    device=trial(parts,q,w,dt,target,True)
                    parity=max(float(np.max(np.abs(np.subtract(a["state"],b["state"]))))
                               for a,b in zip(data,device,strict=True))
                rows.append(dict(shape=label,dt=dt,omega=w,quat=q,trace=data,delta=parity))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--baseline",action="store_true")
    parser.add_argument("--cpu-only",action="store_true")
    args=parser.parse_args()
    rows=suite(not args.cpu_only)
    peak={k:float(max(x[k] for r in rows for x in r["trace"]))
          for k in ("energy","momentum","center_m","angle_rad")}
    print(peak, "cpu_gpu",max(r["delta"] or 0. for r in rows))
    args.output.write_text(json.dumps(dict(rows=rows,peak=peak),allow_nan=False,indent=2))
    if not args.baseline:
        assert len(rows)==18
        for i in range(0,len(rows),3):
            errors=[max(s["angle_rad"] for s in row["trace"]) for row in rows[i:i+3]]
            assert all(fine<coarse/3 for coarse,fine in zip(errors,errors[1:]))
        assert peak["energy"]<1e-9 and peak["momentum"]<1e-9
        assert peak["center_m"]<1e-9 and peak["angle_rad"]<.02
        if not args.cpu_only:
            assert max(r["delta"] for r in rows)<1e-8
