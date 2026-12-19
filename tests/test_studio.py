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
