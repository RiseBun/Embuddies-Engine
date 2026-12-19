"""Open-loop reference replay of identical native actions, without re-planning."""
from pathlib import Path
import os
import json
import argparse
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from embuddies.pick_audit import scenes
from embuddies.tabletop import batch


def reference(xml,scene,trace,*,feedback=False):
    root=ET.parse(xml).getroot()
    root.find("compiler").set("meshdir",str(xml.parent/"assets"))
    root.remove(root.find("keyframe"))
    for b in scene["bodies"][-2:]:
        link=ET.SubElement(root.find("worldbody"),"body",name=b["id"],pos=" ".join(map(str,b["pos"])))
        p=b["parts"][0]
        if b["id"]=="payload":
            ET.SubElement(link,"freejoint")
        if p["kind"]=="box":
            size=np.array(p["size"])/2
        elif p["kind"]=="sphere":
            size=[p["radius"]]
        else:
            size=[p["radius"],p["height"]/2]
        ET.SubElement(link,"geom",type=p["kind"],size=" ".join(map(str,size)),
                      density=str(p.get("density",600)),friction="0.7 0.005 0.0001")
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    d=mj.MjData(m)
    d.qpos[:9]=scene["task"]["goal"]
    z0=d.qpos[11]
    held=[]
    errors=[]
    fingers=scene["pick"]["fingers"]
    reaction=np.zeros((2,3))
    if feedback:
        from embuddies.dynamics import Dynamics
        dyn=Dynamics(scene)
        cfg=scene["pick"]
        policy=dyn.model.pick(d.qpos[:9],dyn.names.index(cfg["link"]),cfg["tip"],
                              [dyn.names.index(k) for k in fingers],trace["estimate"],
                              .115,.10,m.opt.timestep*10)
    def commands():
        if feedback:
            for _ in range(600):
                pair=policy.feedback(d.qpos[:9],reaction,trace["grip_mode"])
                if pair is None:
                    break
                yield dict(action=pair[0],effort=pair[1])
        else:
            yield from trace["frames"][1:]
    for row in commands():
        u=row["action"]
        d.ctrl[:7]=u[:7]
        d.ctrl[7]=u[7]*255/.04
        # The reference uses generalized external forces alongside the original
        # tendon servo. It does not change the XML motor gains or position range.
        d.qfrc_applied[:9]=row.get("effort",0.)
        mj.mj_step(m,d,nstep=10)
        reaction.fill(0.)
        touching=set()
        for i,c in enumerate(d.contact):
            a,b=[m.body(m.geom_bodyid[k]).name for k in c.geom]
            wrench=np.zeros(6)
            mj.mj_contactForce(m,d,i,wrench)
            force=c.frame.reshape(3,3).T@wrench[:3]
            for k,pad in enumerate(fingers):
                if a==pad:
                    reaction[k]-=force
                if b==pad:
                    reaction[k]+=force
            if "payload" in (a,b):
                if wrench[0]>1e-6:
                    touching.add(b if a=="payload" else a)
        held.append(bool(d.qpos[11]-z0>.07 and {"left_finger","right_finger"}<=touching
                         and "desk" not in touching))
        if not feedback:
            errors.append(float(np.linalg.norm(d.qpos[9:12]-row["q"][9:12])))
    return dict(native=trace["success"],reference=len(held)>=5 and all(held[-5:]) and (not feedback or policy.stage()=="done"),
                reference_stop=policy.stage() if feedback else "replay",
                kind=p["kind"],density=p["density"],native_lift_m=trace["frames"][-1]["lift_m"],
                reference_lift_m=float(d.qpos[11]-z0),max_position_difference_m=max(errors,default=None))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",type=int,default=5241)
    args=parser.parse_args()
    xml=Path(os.environ["EMB_PANDA_XML"]).resolve()
    cases=list(scenes(xml,args.seed))
    results=[reference(xml,s,t) for s,t in zip(cases,batch(cases),strict=True)]
    args.output.write_text(json.dumps(dict(seed=args.seed,trials=results),indent=2,allow_nan=False))
    for subset in (results[:24],results[24:]):
        print(len(subset),"native",sum(r["native"] for r in subset),
              "reference",sum(r["reference"] for r in subset),
              "agreement",sum(r["native"]==r["reference"] for r in subset))
