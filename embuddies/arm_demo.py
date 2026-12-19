"""Pre-positioned bilateral pinch benchmark on the imported Menagerie arm."""
import numpy as np
from .arm_import import import_arm
from .dynamics import Dynamics
from . import World


def bench(xml):
    scene=import_arm(xml)
    scene["name"]="Panda · 双指夹持与抬升"
    dyn=Dynamics(scene)
    home=scene["task"]["goal"]
    if dyn.names != [f"link{i}" for i in range(1,8)]+["left_finger","right_finger"]:
        raise ValueError("expected the Panda arm with parallel fingers")
    p=np.mean([dyn.evaluate(k,home,point=[0,.0055,.0445])["position"]
               for k in dyn.names[-2:]],axis=0)
    scene["bodies"].extend([
        dict(id="post",pos=(p-[0,0,.06]).tolist(),
             parts=[dict(id="stand",kind="box",size=[.018,.018,.08],rgba=[.26,.3,.32,1])]),
        dict(id="payload",pos=p.tolist(),joint=dict(type="free"),
             parts=[dict(id="block",kind="box",size=[.04]*3,density=300,rgba=[.88,.42,.08,1])])])
    return scene


def lift(scene):
    dyn=Dynamics(scene)
    q=np.array(scene["task"]["goal"])
    kp=np.array([b["joint"]["kp"] for b in scene["bodies"] if "kp" in b.get("joint",{})])
    q[-2:]=0.
    rows=[]
    w=World.load(scene)
    try:
        initial=w.observe()
        z0=initial.qpos[len(q)+2]
        def record(o,u):
            height=o.qpos[len(q)+2]-z0
            touching=set()
            for c in w.contacts():
                a,b=c["a"][0],c["b"][0]
                if "payload" in (a,b) and np.linalg.norm(c["impulse"])>1e-9:
                    touching.add(b if a=="payload" else a)
            held={"left_finger","right_finger"}<=touching and "post" not in touching
            rows.append(dict(tick=o.tick,q=list(o.qpos),v=list(o.qvel),action=u,
                             lift_m=height,bilateral=held,error=abs(.08-height)))
        record(initial,None)
        for i in range(50):
            if 20<=i<40:
                jac=dyn.evaluate("link7",q,point=[0,0,.21])["jacobian"]
                q+=np.linalg.pinv(jac)@np.array([0,0,.004,0,0,0])
            u=q.copy()
            u[:7]+=dyn.evaluate("link7",q)["effort"][:7]/kp[:7]
            for _ in range(10):
                obs=w.step(u.tolist())
            record(obs,u.tolist())
        return dict(mode="Panda",frames=rows,branches=[],
                    success=all(r["lift_m"]>.07 and r["bilateral"] for r in rows[-5:]))
    finally:
        w.close()
