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


def reference(xml,scene,trace):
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
    for row in trace["frames"][1:]:
        u=row["action"]
        d.ctrl[:7]=u[:7]
        d.ctrl[7]=u[7]*255/.04
        mj.mj_step(m,d,nstep=10)
        touching=set()
        for i,c in enumerate(d.contact):
            a,b=[m.body(m.geom_bodyid[k]).name for k in c.geom]
            if "payload" in (a,b):
                wrench=np.zeros(6)
                mj.mj_contactForce(m,d,i,wrench)
                if wrench[0]>1e-6:
                    touching.add(b if a=="payload" else a)
        held.append(bool(d.qpos[11]-z0>.07 and {"left_finger","right_finger"}<=touching
                         and "desk" not in touching))
        errors.append(float(np.linalg.norm(d.qpos[9:12]-row["q"][9:12])))
    return dict(native=trace["success"],reference=len(held)>=5 and all(held[-5:]),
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
