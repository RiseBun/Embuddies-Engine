"""Compare registered Rust cameras on the same imported articulation."""
from pathlib import Path
import argparse
import json
import os
import statistics
import time

import numpy as np
from PIL import Image
from embuddies import World
from embuddies.tabletop import tabletop


def audit(directory, xml):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    from embuddies.arm_import import import_arm
    surfaces=[]
    scene = tabletop(import_arm(xml,visuals=surfaces),kind="cylinder",size=.074)
    scene["bodies"].append(dict(id="ground",pos=[0,0,-.027],
        parts=[dict(id="floor",kind="box",size=[3.4,3.4,.05],rgba=[.24,.27,.3,1])]))
    for b in scene["bodies"][-3:]:
        for part in b["parts"]:
            part["finish"] = "polymer" if part["id"]=="floor" else "coat"
            if part["id"]=="surface":
                part["finish"]="satin"
    origin = np.array([1.12,-1.18,.96])
    f = np.array([.21,0,.39])-origin
    f /= np.linalg.norm(f)
    right = np.cross(f,[0,0,1])
    right /= np.linalg.norm(right)
    opts = dict(width=640,height=440,origin=origin,axes=[right,np.cross(f,right),f],
                intrinsics=[735,735,319.5,219.5])
    w=World.load(scene)
    report={}
    try:
        w.attach_visuals(surfaces)
        sensor=w.render(**opts)
        proxy=w.render(**opts,shading="studio",workers=6,shadow_samples=4)
        for key in ("depth","normal","part_id"):
            np.testing.assert_array_equal(proxy[key],sensor[key])
        Image.fromarray(proxy["rgb"]).save(out/"proxy.png")
        opts["visual"]=True
        real=w.render(**opts,workers=6)
        assert np.any(sensor["depth"]!=real["depth"])
        report["visual_meshes"]=len(surfaces)
        from embuddies.native_studio import arm_surfaces
        assert len(arm_surfaces(scene))==len(surfaces)
        scene["bodies"][0]["parts"][0]["finish"]="steel"
        assert len(arm_surfaces(scene))<len(surfaces)
        Image.fromarray(sensor["rgb"]).save(out/"sensor.png")
        for workers in [1,6]:
            timings=[]
            for _ in range(4):
                t=time.perf_counter()
                frame=w.render(**opts,shading="studio",workers=workers,shadow_samples=4)
                timings.append(time.perf_counter()-t)
            report[str(workers)]=statistics.median(timings[1:])
            for k in ("depth","normal","part_id"):
                np.testing.assert_array_equal(frame[k],real[k])
            if workers==1:
                first=frame["rgb"]
            else:
                np.testing.assert_array_equal(first,frame["rgb"])
        Image.fromarray(frame["rgb"]).save(out/"studio.png")
        report.update(parts=len(np.unique(frame["part_id"])),tick=frame["tick"],
                      changed=int(np.any(frame["rgb"]!=sensor["rgb"],axis=2).sum()))
        assert report["parts"]>=8 and report["changed"]>20000
        q=list(w.observe().qpos)
        q[0]+=0.45
        view=w.replay_view(q)
        try:
            moved=view.render(**opts,workers=6)
            assert np.count_nonzero(moved["part_id"]!=frame["part_id"])>1000
            np.testing.assert_array_equal(w.render(**opts,workers=6)["depth"],real["depth"])
        finally:
            view.close()
    finally:
        w.close()
    (out/"camera.json").write_text(json.dumps(report,indent=2))
    print("CAMERA_OK",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory")
    audit(parser.parse_args().directory,os.environ["EMB_PANDA_XML"])
