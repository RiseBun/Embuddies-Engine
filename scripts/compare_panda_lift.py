"""Reference-only control replay for the prepositioned Panda pinch benchmark.

Point EMB_PANDA_XML at the local Menagerie asset. Run from a reference
environment. Compare free-body origins at 20 ms boundaries, not contact forces.
"""
from embuddies.arm_demo import bench,lift
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
import os
path=Path(os.environ["EMB_PANDA_XML"]).resolve()
s=bench(path)
r=lift(s)
root=ET.parse(path).getroot()
root.find("compiler").set("meshdir",str(path.parent/"assets"))
root.remove(root.find("keyframe"))
for b in s["bodies"][-2:]:
 link=ET.SubElement(root.find("worldbody"),"body",name=b["id"],pos=" ".join(map(str,b["pos"])))
 part=b["parts"][0]
 if b["id"]=="payload":
  ET.SubElement(link,"freejoint")
 ET.SubElement(link,"geom",type="box",size=" ".join(map(str,np.array(part["size"])/2)),density=str(part.get("density",600)),friction="0.7 0.005 0.0001")
m=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
d=mj.MjData(m)
d.qpos[:9]=s["task"]["goal"]
xyz=[]
for f in r["frames"][1:]:
 u=f["action"]
 d.ctrl[:7]=u[:7]
 d.ctrl[7]=u[7]*255/.04
 mj.mj_step(m,d,nstep=10)
 xyz.append(d.qpos[9:12].copy())
z0=s["bodies"][-1]["pos"][2]
import json
distance=max(np.linalg.norm(x-row["q"][9:12]) for x,row in zip(xyz,r["frames"][1:],strict=True))
report=dict(native_lift_m=r["frames"][-1]["lift_m"],reference_lift_m=xyz[-1][2]-z0,
            reference_min_final_five_m=min(x[2]-z0 for x in xyz[-5:]),
            max_sampled_position_difference_m=distance)
print(json.dumps(report))
if not r["success"] or not report["reference_min_final_five_m"]>.07 or not distance<.005:
    raise ValueError("Panda lift regression")
