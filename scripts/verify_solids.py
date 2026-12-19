"""Installed native wheel gate. No Python modelling or simulation dependencies."""
import sys
for name in ("mujoco", "bpy", "manifold3d", "trimesh", "coacd", "isaaclab", "warp"):
    sys.modules[name] = None

from pathlib import Path
import tempfile
import math
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from embuddies.studio import create
from embuddies.native_studio import bake
from embuddies.dynamics import local_mesh
from embuddies import World, _native
from embuddies.contact import ContactWorld
import json
recipe={"kind":"difference","operands":[{"kind":"box","size":[0.32,0.24,0.04]},{"kind":"cylinder","radius":0.045,"height":0.1}]}
def scene(x=0, sectors=48):
 part=json.loads(json.dumps(recipe))
 part["operands"][1]["sectors"]=sectors
 return dict(dt=.001,bodies=[dict(id="plate",pos=[0,0,.2],parts=[dict(id="bore",**part)]),dict(id="floor",pos=[0,0,-.02],parts=[dict(id="bottom",kind="box",size=[.5,.5,.04])]),dict(id="payload",pos=[x,0,.38],joint=dict(type="free"),parts=[dict(id="ball",kind="sphere",radius=.02)])])


def audit(root):
    assert not _native.HAS_MUJOCO
    root.mkdir(exist_ok=True)
    result = []
    for sectors in (16,48):
        case = scene(sectors=sectors)
        part = case["bodies"][0]["parts"][0]
        mesh = local_mesh(part)
        cells = _native.convex_cells(mesh)
        ref = (.32*.24 - .5*sectors*.045**2*math.sin(math.tau/sectors))*.04
        actual = _native.mesh_moments(mesh)[0]
        total = sum(_native.mesh_moments(c)[0] for c in cells)
        np.testing.assert_allclose([actual,total],ref,rtol=1e-9)
        baked = bake(case)["bodies"][0]["parts"][0]
        np.testing.assert_allclose(mesh[0],baked["vertices"],atol=1e-12)
        assert len(cells) <= 128
        for x,depth,height in [(0,1.,.02),(.09,.78,.24)]:
            data = scene(x,sectors)
            camera = scene(x,sectors)
            camera["bodies"].pop()
            cam = World.load(camera)
            try:
                for gpu in (None,0):
                    frame = cam.render(origin=[x,0,1],width=1,height=1,intrinsics=[1,1,0,0],
                        axes=[[1,0,0],[0,-1,0],[0,0,-1]],cuda_device=gpu)
                    assert abs(frame["depth"][0,0]-depth)<1e-5
            finally:
                cam.close()
            for gpu in ([False,True] if sectors==16 else [False]):
                w = ContactWorld(data,4,2,cuda=gpu)
                before = w.snapshot()
                rows = w.step([[]]*4,400)
                z = rows[0]["bodies"]["payload"]["pos"][2]
                assert all(abs(row["bodies"]["payload"]["pos"][2]-height)<1e-4 for row in rows)
                w.restore(before)
                assert w.step([[]]*4,400)[0]["bodies"]["payload"]["pos"][2] == z
                result.append(dict(sectors=sectors,volume=actual,cells=len(cells),cuda=gpu,
                                   offset=x,z=z,depth=depth))
    with tempfile.TemporaryDirectory() as tmp, TestClient(create(tmp,runtime="rust"),base_url="http://localhost:8096") as c:
        s = c.get("/state").json()
        def post(op,p):
            return c.post("/action/"+op,params={"key":s["key"]},headers={"X-Studio":s["nonce"]},json=p)
        plain = scene()
        plain["bodies"][0]["parts"] = [dict(recipe["operands"][0],id="bore",density=1200)]
        s = post("json",plain).json()
        old = s["key"]
        r = post("geometry",dict(id="bore",recipe=recipe))
        assert r.status_code==200,r.text[:350]
        s = r.json()
        part = s["bodies"][0]["parts"][0]
        assert part["recipe"]==recipe and part["density"]==1200 and s["key"]!=old
        assert abs(s["bodies"][0]["mass"]-actual*1200)<1e-8
        bad = dict(kind="difference",operands=[recipe["operands"][0]]*2)
        assert post("geometry",dict(id="bore",recipe=bad)).status_code==422
        assert c.get("/state").json()["key"]==s["key"]
        export=post("export_mesh",dict(body="plate",id="bore",format="obj"))
        assert export.status_code==200
        (root/"plate.obj").write_bytes(export.content)
        s = post("restore",dict(revision=old)).json()
        assert s["key"]==old
    # Use the native CUDA camera for a direct view of the collision scene.
    for name,x in [("through",0),("blocked",.09)]:
        data=scene(x)
        data["bodies"][0]["parts"][0].update(rgba=[.32,.49,.61,1],finish="satin")
        data["bodies"][1]["parts"][0].update(rgba=[.15,.19,.22,1])
        data["bodies"][2]["parts"][0].update(rgba=[.95,.32,.07,1])
        data["axes"]=[2,1,0,-1,2,math.sqrt(15)]
        world=World.load(data)
        try:
            for t in range(400):
                world.step([])
            view=world.render(width=720,height=540,origin=[.31,-.62,.55],
                shading="studio",shadow_samples=16,cuda_device=0)
            Image.fromarray(view["rgb"]).save(root/(name+".png"))
        finally:
            world.close()
    (root/"plate.json").write_text(json.dumps(recipe))
    (root/"scene-gpu.json").write_text(json.dumps(scene(sectors=16)))
    (root/"scene.json").write_text(json.dumps(scene()))
    (root/"audit.json").write_text(json.dumps(result,indent=2))
    print("SOLIDS_OK",result)

audit(Path(sys.argv[1]))
