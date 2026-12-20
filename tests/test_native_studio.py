import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from embuddies.studio import create


class NativeStudio(unittest.TestCase):
    def setUp(self):
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.root = Path(storage.name)
        self.client = TestClient(create(self.root,runtime="rust"),base_url="http://localhost:8096")
        self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)
        self.state = self.client.get("/state").json()

    def get(self,path,**params):
        r = self.client.get(path,params=dict(key=self.state["key"],**params))
        self.assertEqual(r.status_code,200,r.content[:100])
        return r

    def post(self,op,data,code=200):
        r = self.client.post("/action/"+op,params=dict(key=self.state["key"]),
                             headers={"X-Studio":self.state["nonce"]},json=data)
        self.assertEqual(r.status_code,code,r.content[:240])
        if code==200:
            self.state = r.json()

    def test_visual_override(self):
        from embuddies.arm_import import import_arm
        src = Path(__file__).resolve().parents[1] / "examples/inspection-visual.urdf"
        self.post("json", import_arm(src))
        probe = next(x for x in self.state["bodies"][2]["visuals"] if x["id"]=="probe")
        self.assertTrue(probe["visual"])
        before = self.get("/frame", studio=True).content
        proxy = self.get("/frame", studio=False).content
        self.post("edit_batch", {"ops":[dict(op="visual",body="beam",part="shell",
                                          value=dict(rgba=[0.05,0.8,0.1,1],finish="steel"))]})
        self.assertNotEqual(before, self.get("/frame", studio=True).content)
        self.assertEqual(proxy, self.get("/frame", studio=False).content)

    def test_kinematics_and_timeline(self):
        self.assertEqual(self.state["runtime"],"rust")
        self.assertFalse(list(self.root.rglob("*.xml")))
        self.assertIn("hub1",self.state["proxies"])
        self.post("rua",{})
        trace = self.state["trace"]
        self.assertTrue(trace["success"])
        self.assertEqual(len(trace["branches"]),6)
        self.assertTrue(all(len(b["outcomes"])==8 for b in trace["branches"]))
        poses = self.get("/visual").json()["poses"]
        self.assertEqual(len(poses),len(trace["frames"]))
        self.assertEqual(trace["frames"][-1]["tick"],480)
        self.assertFalse(np.allclose(poses[0][4],poses[-1][4]))
        np.testing.assert_allclose(poses[-1][2][:3],[-0.22,0,0.18])
        first = self.get("/frame",step=0).content
        self.assertEqual(first[:2],b"\xff\xd8")
        self.assertNotEqual(first,self.get("/frame",step=42).content)
        self.assertEqual(first,self.get("/frame",step=0).content)
        self.assertNotEqual(first,self.get("/frame",step=0,studio=True).content)
        import h5py, io
        export = self.client.post("/action/dataset",params=dict(key=self.state["key"]),
                                  headers={"X-Studio":self.state["nonce"]},json={"quality":True})
        self.assertEqual(export.status_code,200,export.content[:100])
        with h5py.File(io.BytesIO(export.content)) as h:
            self.assertEqual(h.attrs["renderer"],"emb-camera-v3")
            self.assertEqual(h.attrs["shadow_samples"],16)
            self.assertTrue(h.attrs["replay_verified"])
            np.testing.assert_array_equal(h["tick"][:],np.arange(10,481,10))
            self.assertEqual(h["rgb"].shape,(48,120,160,3))
            np.testing.assert_allclose(h["qpos"][:],[f["q"] for f in trace["frames"][1:]])

    def test_joint_response(self):
        axis = self.state["limit_joints"][0]
        name = axis["id"]
        params = dict(time_constant=0.02,damping_ratio=0.8)
        self.post("limit_response",dict(id=name,response=params))
        key = self.state["key"]
        bodies = self.get("/file/physics.json").json()["bodies"]
        joints = {b["id"]:b.get("joint",{}) for b in bodies}
        for member in [name,*axis["followers"]]:
            self.assertEqual(joints[member]["limit_response"],params)
        self.post("limit_response",dict(id=name,response=dict(params,time_constant=1e-9)),422)
        self.post("limit_response",dict(id="missing",response=params),422)
        self.assertEqual(self.client.get("/state").json()["key"],key)
        self.post("limit_response",dict(id=name,response=None))
        self.assertIsNone(self.state["limit_joints"][0]["response"])
        self.post("restore",dict(revision=key))
        self.assertEqual(self.state["limit_joints"][0]["response"],params)

    def test_native_edit_view(self):
        from embuddies.cuda_contact_audit import box
        self.assertNotIn(b"/three.js", self.get("/").content)
        self.assertNotIn(b"/viewport.js", self.get("/").content)
        for script in ("/three.js","/viewport.js"):
            self.assertEqual(self.client.get(script).status_code,404)
        scene=dict(dt=.001,bodies=[box("base",[0,0,-.02],[1,1,.04]),
                   box("probe",[0,0,.25],[.08,.08,.08],joint=dict(type="free"))])
        self.post("json",scene)
        key=self.state["key"]
        def request(op,data,code=200):
            r=self.client.post("/action/"+op,params=dict(key=key),
                headers={"X-Studio":self.state["nonce"]},json=data)
            self.assertEqual(r.status_code,code,r.content[:180])
            return r
        cfg=dict(camera=[90,-30,1.6,1.6],start=[.5,.5],end=[.58,.48],axis="x",snap=True)
        hit=request("pick",cfg).json()
        self.assertEqual((hit["body"],hit["part"]),("probe","probe_shape"))
        self.assertTrue(hit["movable"])
        self.assertAlmostEqual(hit["point"][1],-.04,places=5)
        dx=hit["delta"][0]
        self.assertGreater(dx,.05)
        self.assertAlmostEqual(dx*100,round(dx*100))
        self.assertEqual(hit["delta"][1:],[0.,0.])
        request("pick",dict(cfg,start=[2,0]),422)
        request("pick",dict(cfg,axis="unknown"),422)
        request("pick",dict(cfg,step=42),422)
        for studio in [True,False]:
            self.assertEqual(request("pick",dict(cfg,studio=studio)).json()["part"],hit["part"])
        move=dict(camera=cfg["camera"],body="probe",pos=[dx,0,.25])
        self.assertTrue(request("move_preview",move).content.startswith(b"\xff\xd8"))
        request("move_preview",dict(move,pos=[0,0,0]),422)
        self.assertEqual(self.get("/state").json()["history"],self.state["history"])
        self.post("move_body",move)
        self.assertEqual(self.state["bodies"][1]["pos"],move["pos"])
        request("move_body",move,422)
        self.post("restore",dict(revision=key))
        self.assertEqual(self.state["bodies"][1]["pos"],[0,0,.25])

    def test_batch_editor(self):
        import json
        root = Path(__file__).resolve().parents[1] / "examples"
        self.post("json", json.loads((root/"linear.json").read_bytes()))
        key = self.state["key"]
        patch = json.loads((root/"workcell-edit.json").read_bytes())
        response = self.client.post("/action/edit_preview",params={"key":key},
            headers={"X-Studio":self.state["nonce"]},json=patch)
        self.assertEqual(response.status_code,200,response.content[:200])
        report = response.json()
        self.assertEqual(self.client.get("/state").json()["key"],key)
        self.post("edit_batch",dict(patch,base="stale"),422)
        self.post("edit_batch",dict(patch,base=report["base"]))
        self.assertEqual(self.state["edit_report"],report)
        self.assertEqual(self.state["bodies"][-1]["id"],"carrier")
        self.post("restore",dict(revision=key))
        self.assertEqual(len(self.state["bodies"]),3)

    def test_transactions(self):
        original = self.state["key"]
        self.post("edit",dict(id="cover1",pos=[0,-0.053,0],density=1120,
                              color="#996677",scale=1,friction=0.5))
        self.assertNotEqual(self.state["key"],original)
        self.post("restore",dict(revision=original))
        self.assertEqual(self.state["key"],original)
        scene = self.get("/file/scene.json").json()
        scene["bodies"][-1]["pos"] = [0,0,0.08]
        self.post("json",scene,422)
        self.assertEqual(self.client.get("/state").json()["key"],original)
        self.post("cell",{},422)
        self.post("train",dict(mode="ppo",backend="warp",updates=1),422)
        self.post("preset",dict(joints=5))
        self.assertEqual(self.state["nu"],5)
        self.assertEqual(self.get("/file/physics.json").json()["collision_proxies"]["hub1"],"cylinder_48")

    def test_mass_readout(self):
        from embuddies.dynamics import body_properties
        scene = self.get("/file/physics.json").json()
        for b, view in zip(scene["bodies"],self.state["bodies"],strict=True):
            m,c,t = body_properties(b)
            readout = view["mass_properties"]
            self.assertEqual(view["mass"],m)
            self.assertEqual(readout["mass_kg"],m)
            self.assertEqual(readout["center_m"],c)
            self.assertEqual(readout["inertia_kg_m2"],t)
            self.assertEqual(readout["source"],"explicit" if "inertial" in b else "geometry")

    def test_pyramid(self):
        params = dict(time_constant=.02,damping_ratio=1.,cone="pyramid")
        self.post("response",dict(response=params))
        self.assertEqual(self.state["response"],params)
        self.assertEqual(self.get("/file/physics.json").json()["contact_response"],params)
        self.post("response",dict(response=dict(params,cone="invalid")),422)
        self.assertEqual(self.client.get("/state").json()["response"],params)

    def test_relaxation(self):
        params = dict(time_constant=.02,damping_ratio=1.)
        self.post("response",dict(response=params))
        self.assertEqual(self.state["response"],params)
        self.assertEqual(self.get("/file/physics.json").json()["contact_response"],params)

    def test_response(self):
        before = self.state["key"]
        self.post("response",dict(response=dict(stiffness=10000,damping=-5)),422)
        self.assertEqual(self.client.get("/state").json()["key"],before)
        params = dict(stiffness=10000,damping=100)
        self.post("response",dict(response=params))
        self.assertEqual(self.state["response"],params)
        self.assertEqual(self.get("/file/physics.json").json()["contact_response"],params)
        self.post("restore",dict(revision=before))
        self.assertIsNone(self.state["response"])

    def test_stl(self):
        from embuddies import _native
        resp = self.client.post("/action/stl",params=dict(key=self.state["key"]),
             headers={"X-Studio":self.state["nonce"]},content=_native.encode_mesh(_native.primitive("box",[1.]*3),"stl"))
        self.assertEqual(resp.status_code,200,resp.content[:160])
        self.state = resp.json()
        self.assertIn("convex_cells",self.state["proxies"].values())
        self.assertEqual(self.get("/visual").json()["scene"]["bodies"][-1]["parts"][0]["kind"],"mesh")

    def test_obj_roundtrip(self):
        from embuddies import _native
        original = self.state["key"]
        def upload(raw):
            return self.client.post("/action/obj", params=dict(key=self.state["key"],unit="mm"),
                headers={"X-Studio":self.state["nonce"]},content=raw)
        self.assertEqual(upload(b"mtllib ignore\nf 1 2 3").status_code,422)
        self.assertEqual(self.client.get("/state").json()["key"],original)
        data = _native.encode_mesh(_native.primitive("box",[40,50,60]),"obj")
        result = upload(data)
        self.assertEqual(result.status_code,200,result.content[:256])
        self.state = result.json()
        part = self.state["bodies"][-1]["parts"][0]
        for fmt in ("obj","stl"):
            resp = self.client.post("/action/export_mesh",params=dict(key=self.state["key"]),
                headers={"X-Studio":self.state["nonce"]},
                json=dict(format=fmt,body=part["body"],id=part["id"]))
            self.assertEqual(resp.status_code,200,resp.content[:128])
            v,f = _native.decode_mesh(resp.content,fmt)
            np.testing.assert_allclose(np.ptp(v,axis=0),[.04,.05,.06],atol=1e-8)
            self.assertEqual(len(f),12)
        self.assertEqual(self.client.get("/state").json()["key"],self.state["key"])
