import json
from pathlib import Path
import tempfile, unittest
from unittest.mock import patch
import trimesh
import numpy as np
from fastapi.testclient import TestClient
from embuddies.design import DEFAULT, design, Plan
from embuddies.studio import create
from embuddies.desk import Desk, geometry
from embuddies.scene import compile_scene


class TestStudio(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.client = TestClient(create(self.path), base_url="http://localhost:8096")
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.state = self.client.get("/state").json()
        self.headers = {"X-Studio": self.state["nonce"]}

    def post(self, op, data, key=None, code=200):
        r = self.client.post(
            "/action/" + op,
            params=dict(key=key or self.state["key"]),
            json=data,
            headers=self.headers,
        )
        self.assertEqual(r.status_code, code, r.text[:250])
        if code == 200:
            self.state = r.json()
        return r

    def test_visibility(self):
        self.assertIn("Studio", self.client.get("/").text)
        self.assertEqual(
            self.client.get("/state", headers={"Host": "external.invalid"}).status_code,
            403,
        )
        self.assertEqual(self.client.post("/action/rua").status_code, 403)
        self.assertEqual(
            self.client.post(
                "/action/rua",
                headers=dict(self.headers, origin="https://external.invalid"),
            ).status_code,
            403,
        )
        for ratio in (0.64, 1.8):
            frame = self.client.get(
                "/frame", params=dict(key=self.state["key"], ratio=ratio)
            )
            self.assertEqual(frame.content[:2], b"\xff\xd8")

    def test_revision(self):
        original = self.state["key"]
        self.post(
            "edit",
            dict(
                id="cover1",
                pos=[0, -0.053, 0],
                density=1120,
                color="#996677",
                scale=1,
                friction=0.5,
            ),
        )
        self.assertNotEqual(self.state["key"], original)
        self.post("goal", dict(goal=[0] * 3), key=original, code=422)
        self.post("restore", dict(revision=original))
        self.assertEqual(self.state["key"], original)
        self.post(
            "json",
            dict(
                bodies=[
                    dict(id="one", parts=[dict(id="two", kind="file", file="unknown")])
                ]
            ),
            code=422,
        )

    def test_design(self):
        with self.assertRaises(ValueError):
            Plan.model_validate(dict(DEFAULT, goal=[3] * 3))
        with patch(
            "embuddies.studio.request_plan",
            return_value=dict(DEFAULT, name="automatic"),
        ):
            self.post("generate", dict(prompt="test scene"))
        self.assertEqual(self.state["name"], "automatic")
        self.post("rua", {})
        trace = self.state["trace"]
        self.assertEqual(len(trace["branches"]), 6)
        self.assertTrue(trace["success"])
        self.assertEqual(trace["frames"][-1]["tick"], 480)
        self.assertEqual(len(trace["branches"][0]["outcomes"]), 8)
        self.assertEqual(
            self.client.get(
                "/file/trace.json", params=dict(key=self.state["key"])
            ).json(),
            trace,
        )

    def test_import(self):
        data = trimesh.creation.box().export(file_type="stl")
        self.assertRaises(ValueError, geometry, data[:90])
        resp = self.client.post(
            "/action/stl",
            params=dict(key=self.state["key"]),
            headers=self.headers,
            content=data,
        )
        self.assertEqual(resp.status_code, 200, resp.text[:200])
        self.assertEqual(len(resp.json()["bodies"]), len(self.state["bodies"]) + 1)
        key = resp.json()["key"]
        saved = self.client.get("/file/scene.json", params=dict(key=key)).json()
        self.post("json", saved, key=key)
        self.assertEqual(len(self.state["bodies"]), len(saved["bodies"]))

    def test_clearance(self):
        for n in range(2, 7):
            m = compile_scene(
                design(dict(DEFAULT, joints=n, goal=[0.1] * n)), self.path / f"test{n}"
            )
            self.assertEqual(m.nu, n)
            self.assertGreater(m.body("axis1").pos[2] - 0.095, 0.004)
            self.assertEqual(m.geom("surface_h0").type[0], 6)

    def test_paired_gate(self):
        from embuddies.audit import compare, evaluate, digest
        from embuddies.learn import network
        import torch

        root = self.path / self.state["key"]
        xml = root / "world.xml"
        n = len(self.state["goals"])
        folder = root / "job-test"
        folder.mkdir()
        checkpoint = folder / "policy.pt"
        torch.save({"policy": network(n, n).state_dict()}, checkpoint)
        (folder / "report.json").write_text(
            json.dumps(
                dict(
                    seed=5,
                    eval_worlds=3,
                    dof=n,
                    eval_sha256=digest(xml),
                    policy_sha256=digest(checkpoint),
                )
            )
        )
        result = evaluate(xml, folder)
        self.assertEqual(result["step_metric_disagreement"], [])
        self.assertEqual(len(result["peak"]), 3)
        self.assertRaises(ValueError, compare, result, result)
        other = dict(result, backend="warp")
        other["held"] = [not result["held"][0]] + result["held"][1:]
        self.assertEqual(compare(result, other)["disagree"], [0])
        other["identity"] = {}
        self.assertRaises(ValueError, compare, result, other)
        self.assertEqual(
            self.client.get(
                "/file/paired.json", params=dict(key=self.state["key"])
            ).status_code,
            404,
        )
        checkpoint.write_bytes(b"bad")
        self.assertRaises(ValueError, evaluate, xml, folder)

    def test_material_pose(self):
        import mujoco as mj
        def read(name):
            response=self.client.get("/file/"+name,params=dict(key=self.state["key"]))
            return response.content
        def poses():
            return self.client.get("/visual",params=dict(key=self.state["key"])).json()
        for name in ["three.js","viewport.js"]:
            self.assertEqual(self.client.get("/"+name).status_code,200)
        self.post("rua",{})
        view=poses()
        m=mj.MjModel.from_xml_string(read("world.xml").decode())
        d=mj.MjData(m)
        self.assertEqual(len(view["poses"]),len(self.state["trace"]["frames"]))
        for j in (0,7,-1):
            d.qpos[:]=self.state["trace"]["frames"][j]["q"]
            mj.mj_forward(m,d)
            for i,b in enumerate(view["scene"]["bodies"]):
                bid=m.body(b["id"]).id
                np.testing.assert_allclose(view["poses"][j][i],np.r_[d.xpos[bid],d.xquat[bid]],atol=1e-12)
        b=next(b for b in self.state["bodies"] if b["id"]=="axis2")
        part=next(p for p in b["parts"] if p["id"]=="cover1")
        values=dict(id=part["id"],pos=part["pos"],density=part["density"],friction=part["friction"],scale=1,color="#557788")
        self.post("edit",dict(values,finish="invalid"),code=422)
        self.post("edit",dict(values,finish="steel"))
        self.assertIn('"steel"',read("scene.json").decode())
        changed=mj.MjModel.from_xml_string(read("world.xml").decode())
        for prop in ("body_mass","body_inertia","geom_contype","geom_conaffinity","geom_friction","geom_size"):
            np.testing.assert_allclose(getattr(m,prop),getattr(changed,prop),atol=1e-12)

    def test_rust_view_matches_reference_kinematics(self):
        import mujoco as mj
        from embuddies.native_studio import compile_native
        from scipy.spatial.transform import Rotation
        scene = design(DEFAULT)
        m = compile_scene(scene,self.path/"ref")
        d = mj.MjData(m)
        model = compile_native(scene, self.path)
        self.addCleanup(model.world.close)
        self.assertEqual(model.nu,m.nu)
        for q in ([0,0,0],[0.2,-0.4,0.17],[-0.75,0.11,0.88]):
            pose = list(model.world.observe().qpos)
            pose[:3] = q
            pose[3:6] = [0.24,0.19,0.14]
            d.qpos[:] = pose
            mj.mj_forward(m,d)
            rows = model.poses({"q":pose})
            for row,body in zip(rows,scene["bodies"],strict=True):
                ref = d.body(body["id"])
                np.testing.assert_allclose(row[:3],ref.xpos,atol=1e-10,rtol=0)
                rotation = Rotation.from_quat(np.roll(row[3:],-1)).as_matrix()
                np.testing.assert_allclose(rotation,ref.xmat.reshape(3,3),atol=1e-10,rtol=0)
