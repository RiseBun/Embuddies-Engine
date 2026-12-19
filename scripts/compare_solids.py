"""Replay the generated convex collision geometry in the reference solver."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
import mujoco as mj
from embuddies import _native
from embuddies.dynamics import local_mesh


def text(rows):
    return " ".join(str(x) for row in rows for x in row)


def compare(part, offset):
    root = ET.Element("mujoco")
    ET.SubElement(root, "option", timestep=".001", gravity="0 0 -9.81")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world,"geom",type="box",size=".25 .25 .02",pos="0 0 -.02")
    for i,(v,f) in enumerate(_native.convex_cells(local_mesh(part))):
        ET.SubElement(assets,"mesh",name=f"cell{i}",vertex=text(v),face=text(f))
        ET.SubElement(world,"geom",type="mesh",mesh=f"cell{i}",pos="0 0 .2")
    ball = ET.SubElement(world,"body",name="ball",pos=f"{offset} 0 .38")
    ET.SubElement(ball,"freejoint")
    ET.SubElement(ball,"geom",type="sphere",size=".02",density="600")
    model = mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    d = mj.MjData(model)
    mj.mj_step(model,d,nstep=400)
    return float(d.qpos[2])


folder=Path(sys.argv[1])
part=json.loads((folder/"plate.json").read_bytes())
checks=[]
for row in json.loads((folder/"audit.json").read_bytes()):
    part["operands"][1]["sectors"]=row["sectors"]
    z=compare(part,row["offset"])
    assert abs(row["z"]-z)<.001 and (z<.1)==(row["offset"]==0)
    checks.append(dict(row,mujoco_z=z,delta_m=abs(z-row["z"])))
print("REFERENCE_BORE_OK",mj.__version__,max(x["delta_m"] for x in checks))
(folder/"reference.json").write_text(json.dumps(dict(mujoco=mj.__version__,checks=checks),indent=2))
