"""Verify native product lighting against sensor rays and CUDA replay rows."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from embuddies import World
from embuddies.cuda_contact_audit import box


def unit(v):
    return v/np.linalg.norm(v)


def verify(out):
    out.mkdir(exist_ok=True,parents=True)
    origin=[.28,.46,.33]
    forward=unit(np.subtract([.018,.018,.11],origin))
    right=unit(np.cross(forward,[0.,0.,1.]))
    axes=np.array([right,np.cross(forward,right),forward]).tolist()
    report=[]
    for n in [0,1,6]:
        source=dict(kind="box",size=[.16,.16,.1])
        shape=dict(kind="bevel",segments=n,radius=.03,source=source) if n else source
        block=dict(id="block",pos=[0,0,.12],parts=[dict(id="case",**shape,finish="satin",rgba=[.34,.47,.56,1])])
        probe=dict(id="probe",joint=dict(type="free"),pos=[.078,.078,.21],
                   parts=[dict(kind="sphere",radius=.005,id="tip",rgba=[1,.35,.07,1])])
        scene=dict(dt=.0005,bodies=[block,box("floor",[0,0,-.02],[1,1,.04]),probe])
        w=World.load(scene)
        try:
            cfg=dict(origin=origin,axes=axes,width=166,height=149,workers=4)
            quality=dict(shading="studio",shadow_samples=16)
            sensor=w.render(**cfg)
            studio=w.render(**cfg,**quality)
            gpu=w.render(**cfg,**quality,cuda_device=0)
            q=list(w.observe().qpos)
            other=q.copy()
            other[2]-=.06
            batch=w.render(**cfg,**quality,cuda_device=0,poses=[other,q,other])
            for key in ["normal","part_id","depth","rgb"]:
                np.testing.assert_array_equal(batch[key][1],gpu[key])
                np.testing.assert_array_equal(batch[key][0],batch[key][2])
                if key!="rgb":
                    np.testing.assert_array_equal(studio[key],sensor[key])
                    np.testing.assert_array_equal(gpu[key],sensor[key])
            diff=np.abs(studio["rgb"].astype(float)-gpu["rgb"])
            assert diff.max()<=1,diff.max()
            assert np.any(sensor["rgb"]!=gpu["rgb"])
            full=w.render(540,480,origin=origin,axes=axes,**quality,cuda_device=0)
            Image.fromarray(full["rgb"]).save(out/f"studio-{n}.png")
            row=dict(segments=n,peak=float(diff.max()),mean=float(diff.mean()),
                     sensor={k:hashlib.sha256(sensor[k].tobytes()).hexdigest()
                             for k in ("normal","part_id","depth","rgb")})
            print(n,row["peak"],row["mean"])
            report.append(row)
        finally:
            w.close()
    (out/"audit.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    verify(Path(sys.argv[1]))
