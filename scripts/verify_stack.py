"""Contact objectivity, stack drift and CPU/CUDA replay vs MuJoCo 3.3.1."""
import json
from pathlib import Path
import sys

import numpy as np
import mujoco as mj
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import box


def scene(count, angle, speed, mu):
    table = box("floor",[0,0,-.02],[2,2,.04])
    bodies = [table]
    # Rotate the assembly and velocity together about gravity.
    c,s = np.cos(angle),np.sin(angle)
    quat = [np.cos(angle/2),0.,0.,np.sin(angle/2)]
    velocity = [speed*c,speed*s,0.]
    for i in range(count):
        bodies.append(box(f"b{i}",[0,0,.025+.05*i],[.12,.075,.05],
                          joint={"type":"free"},quat=quat,velocity=velocity))
    for obj in bodies:
        obj["parts"][0]["friction"]=mu
    return dict(dt=.001,analytic_collisions=True,bodies=bodies)


def reference(spec):
    def fmt(v):
        return " ".join(map(str,v))
    xml=[]
    for obj in spec["bodies"]:
        part=obj["parts"][0]
        joint="<freejoint/>" if "joint" in obj else ""
        xml.append(f'<body pos="{fmt(obj["pos"])}" quat="{fmt(obj.get("quat",[1,0,0,0]))}">{joint}'
                   f'<geom type="box" size="{fmt(np.array(part["size"])/2)}" density="{part["density"]}" '
                   f'friction="{part["friction"]} 0.005 0.0001" condim="3"/></body>')
    m=mj.MjModel.from_xml_string('<mujoco><option timestep="0.001" cone="elliptic" '
        'iterations="100" tolerance="1e-12"/><worldbody>'+"".join(xml)+'</worldbody></mujoco>')
    d=mj.MjData(m)
    for j,obj in enumerate(spec["bodies"][1:]):
        d.qvel[6*j:6*j+3]=obj["velocity"]
    return m,d


def measure(count, angle, speed, mu, cuda=True):
    spec=scene(count,angle,speed,mu)
    m,d=reference(spec)
    sims=[ContactWorld(spec)]
    if cuda:
        sims.append(ContactWorld(spec,2,cuda=True))
    parity=0.
    trace=[]
    for step in range(50):
        mj.mj_step(m,d,nstep=20)
        states=[]
        for j,sim in enumerate(sims):
            rows=sim.step([[]]*(1+j),20)
            assert rows[0]==rows[-1]
            state=rows[0]
            poses=np.array([state["bodies"][f"b{k}"]["pos"] for k in range(count)])
            states.append(poses)
            if step==24:
                snap=sim.snapshot()
                expected=sim.step([[]]*(1+j),10)
                sim.restore(snap)
                assert sim.step([[]]*(1+j),10)==expected
                sim.restore(snap)
        parity=max(parity,np.max(abs(states[-1]-states[0])).item())
        trace.append([states[0],d.qpos.reshape(-1,7)[:,:3].copy()])
    a=np.array(trace)
    assert np.isfinite(a).all()
    def metrics(v):
        x,y,z=v[-1,-1]
        return dict(longitudinal_mm=float(1000*(x*np.cos(angle)+y*np.sin(angle))),
                    transverse_mm=float(1000*(-x*np.sin(angle)+y*np.cos(angle))),
                    height_error_mm=float(1000*(z-(.05*count-.025))),
                    peak_lateral_mm=float(1000*np.max(np.linalg.norm(v[:,:,:2],axis=-1))),
                    tail_jitter_um=float(np.ptp(v[-10:,-1,2])*1e6))
    return dict(count=count,angle=angle,speed=speed,mu=mu,engine=metrics(a[:,0]),
                reference=metrics(a[:,1]),max_cuda_delta_m=parity)


if __name__=="__main__":
    assert mj.__version__=="3.3.1"
    cases=[(k,0.,0.,.7) for k in (2,4,6,8)]
    cases+=[(1,a,.85,.36) for a in (0.,.31,.73,1.13)]
    results=[]
    for case in cases:
        r=measure(*case,cuda="--cpu" not in sys.argv)
        results.append(r)
        print(case, *[round(x,5) for x in r["engine"].values()],r["max_cuda_delta_m"],flush=True)
    Path(sys.argv[1]).write_text(json.dumps(results,allow_nan=False,indent=2))
    if "--baseline" not in sys.argv:
        assert max(x["max_cuda_delta_m"] for x in results)<1e-7
        towers=[x["engine"] for x in results if not x["speed"]]
        assert max(v["peak_lateral_mm"] for v in towers)<.2
        assert max(v["tail_jitter_um"] for v in towers)<20
        sliding=[x for x in results if x["speed"]]
        assert np.ptp([x["engine"]["longitudinal_mm"] for x in sliding])<.001
        for x in sliding:
            assert abs(x["engine"]["transverse_mm"])<.01
            assert abs(x["engine"]["longitudinal_mm"]-x["reference"]["longitudinal_mm"])<1.
