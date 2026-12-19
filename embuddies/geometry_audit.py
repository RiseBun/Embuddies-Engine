"""Cross-check two native contact laws against MuJoCo using an angle sweep."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import mujoco as mj

from .scene import compile_scene
from .contact import ContactWorld


def audit():
    dt, steps = 0.001, 1500
    response = dict(stiffness=10000., damping=100.)
    scene = dict(dt=dt, analytic_collisions=True, bodies=[
        dict(id="table",pos=[0,0,0.1],parts=[
            dict(id="tabletop",kind="box",size=[2.,2.,0.1])]),
        dict(id="probe",joint=dict(type="free"),pos=[0.,0.,0.41],parts=[
            dict(id="cyl",kind="cylinder",radius=0.04,height=0.13)])
    ])
    with tempfile.TemporaryDirectory() as tmp:
        model = compile_scene(scene,Path(tmp))
    records = []
    # Report both initial diagnostics and a separate uniform grid, including disagreements.
    for group,angles in [("diagnostic",[0.,np.pi/2,0.1,0.77]),
                         ("grid",np.linspace(0,np.pi/2,18)[1:-1])]:
        for angle in angles:
            quat = [float(np.cos(angle/2)),0.,float(np.sin(angle/2)),0.]
            scene["bodies"][1]["quat"] = quat
            data = mj.MjData(model)
            data.qpos[3:7] = quat
            mj.mj_step(model,data,nstep=steps)
            def state(p,q):
                vertical = abs(1.-2*(q[1]**2+q[2]**2))
                return dict(position=list(p),axis_alignment=vertical,
                            posture="upright" if vertical>0.95 else "side" if vertical<0.05 else "tilted")
            ref = state(data.qpos[:3],data.qpos[3:7])
            row = dict(group=group,angle_rad=angle,mujoco=ref)
            for key,params in [("rigid",None),("compliant",response)]:
                sim = ContactWorld(dict(scene,contact_response=params))
                body = sim.step([[]],steps)[0]["bodies"]["probe"]
                value = state(body["pos"],body["quat"])
                value["distance_mm"] = float(np.linalg.norm(data.qpos[:3]-body["pos"])*1000)
                value["agrees"] = value["posture"] == ref["posture"]
                row[key] = value
            records.append(row)
    scores = {}
    for group in ("diagnostic","grid"):
        subset = [r for r in records if r["group"]==group]
        scores[group] = {key:dict(n=len(subset),posture_matches=sum(r[key]["agrees"] for r in subset),
                          mean_distance_mm=float(np.mean([r[key]["distance_mm"] for r in subset])))
                         for key in ("rigid","compliant")}
    return dict(mujoco=mj.__version__,steps=steps,dt=dt,response=response,summary=scores,records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    report = audit()
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report["summary"]))
