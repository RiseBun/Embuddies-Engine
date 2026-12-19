"""Run with the native wheel and a CUDA GPU. Verify material, collision and sensor edits."""
import json
import sys
import tempfile
from pathlib import Path

for name in ("bpy", "mujoco", "trimesh", "isaaclab", "manifold3d"):
    sys.modules[name] = None

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from embuddies.studio import create
from embuddies import _native
from embuddies.contact import ContactWorld
from embuddies.dynamics import local_mesh
from embuddies.cuda_contact_audit import box


def unit(v):
    return v/np.linalg.norm(v)


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    platform = box("fixture",[0,0,.12],[.16,.16,.1])
    part = platform["parts"][0]
    part.update(id="block",rgba=[.34,.47,.56,1],finish="satin")
    probe = dict(id="probe",joint=dict(type="free"),pos=[.078,.078,.21],
                 parts=[dict(kind="sphere",radius=.005,id="tip",rgba=[1,.35,.07,1])])
    scene=dict(dt=.0005,bodies=[platform,box("floor",[0,0,-.02],[1,1,.04]),probe])
    source=dict(kind="box",size=part["size"])
    origin=[.32,.43,.36]
    forward=unit(np.subtract([0,0,.115],origin))
    right=unit(np.cross(forward,[0.,0.,1.]))
    axes=[right,np.cross(forward,right),forward]
    results=[]
    with tempfile.TemporaryDirectory() as tmp, TestClient(create(tmp,runtime="rust"),base_url="http://localhost:8096") as c:
        s=c.get("/state").json()
        def post(op,data,status=200):
            r=c.post("/action/"+op,params={"key":s["key"]},headers={"X-Studio":s["nonce"]},json=data)
            assert r.status_code==status,r.text[:400]
            return r.json()
        s=post("json",scene)
        for n in [0,1,6]:
            recipe=dict(kind="bevel",source=source,radius=.03,segments=n) if n else source
            if n:
                s=post("geometry",dict(id="block",recipe=recipe))
                mesh=local_mesh(recipe)
                assert len(_native.convex_cells(mesh))==1
                assert abs(s["bodies"][0]["mass"]-_native.mesh_moments(mesh)[0]*part["density"])<1e-7
            assert s["bodies"][0]["parts"][0]["recipe"]==recipe
            spec=dict(scene,bodies=[dict(platform,parts=[dict(recipe,id="block",density=500,
                        friction=.8,rgba=part["rgba"],finish="satin")]),*scene["bodies"][1:]])
            (out/f"scene{n}.json").write_text(json.dumps(spec,indent=2))
            cpu=ContactWorld(spec)
            gpu=ContactWorld(spec,8,cuda=True)
            peak=0.
            for t in range(11):
                if t in (0,10):
                    image=gpu.render(560,480,indices=[0],origin=origin,axes=np.array(axes).tolist(),
                                     shading="studio",shadow_samples=8)
                    Image.fromarray(image["rgb"][0]).save(out/f"bevel{n}-{t}.png")
                if t==10:
                    break
                p=cpu.step([[]],80)[0]["bodies"]["probe"]["pos"]
                for row in gpu.step([[]]*8,80):
                    peak=max(peak,max(abs(np.subtract(p,row["bodies"]["probe"]["pos"]))))
            assert peak<1e-7 and abs(p[2]-(.005 if n else .175))<.0003,(peak,p)
            results.append(dict(segments=n,mass=s["bodies"][0]["mass"],probe_z=p[2],peak=peak))
            gpu.release_camera()
        post("geometry",dict(id="block",recipe=dict(recipe,radius=.06)),422)
        assert c.get("/state").json()["key"]==s["key"]
    (out/"results.json").write_text(json.dumps(results,indent=2))
    print("BEVEL_OK",results)


if __name__=="__main__":
    main(Path(sys.argv[1]))
