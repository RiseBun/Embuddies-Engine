import tempfile, unittest, json, hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj
import trimesh
from embuddies.robot import Robot, Reach, chain, compile_scene
from embuddies.live import Session, change
from embuddies.transfer import identify, shadow, ingest, reconstruct
from embuddies.assets import Catalog
from embuddies.mimic import retarget


class Platform(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = chain(2)
        self.model = compile_scene(self.scene, self.root)
        self.xml = self.root / "world.xml"

    def test_transaction(self):
        session = Session(self.scene)
        self.addCleanup(session.close)
        o = session.step([0.2, 0.1], 0)
        self.assertEqual(session.patch({"link0": {"pos": [0, 0.1, 0.3]}}, 0), 1)
        np.testing.assert_allclose(session.model.body("link0").pos, [0, 0.1, 0.3])
        np.testing.assert_allclose(session.world.observe().qpos, o.qpos)
        self.assertEqual(session.world.observe().tick, 1)
        with self.assertRaises(ValueError):
            session.step([0, 0], 0)
        with self.assertRaises(ValueError):
            session.patch({"bar0": {"size": [0, 0, 1]}}, 1)
        self.assertEqual(session.step([0.2, 0.1], 1).tick, 2)
        mass = session.model.body_mass[1]
        session.patch({"bar0": {"density": 800}}, 1)
        self.assertGreater(session.model.body_mass[1], mass)
        self.assertEqual(session.world.observe().tick, 2)
        with self.assertRaises(ValueError):
            session.patch({"unknown": {"pos": [1, 2, 3]}}, 2)

    def test_cycle(self):
        with self.assertRaises(ValueError):
            change(self.scene, {"link0": {"parent": "link1"}})

    def test_batch(self):
        e = Reach([self.xml] * 4)
        self.addCleanup(e.close)
        e.reset(np.zeros((4, 2)))
        with self.assertRaises(ValueError):
            e.batch.step([[0, 0]] * 3 + [[0, 1.01]], 2)
        a = e.batch.step([[0.1, 0.2]] * 4, 10)
        self.assertTrue(all(row[0] == 10 for row in a))
        b = e.batch.reset([True, False, True, False])
        self.assertEqual([x[0] for x in b], [0, 10, 0, 10])
        np.testing.assert_allclose(b[1][3], a[1][3])

    def test_replay(self):
        r = Robot(self.xml)
        with self.assertRaises(ValueError):
            shadow(r, r.names, [0, 0.01], [[0, 0], [0, 1]], [1, 1])
        with self.assertRaises(ValueError):
            shadow(r, r.names[::-1], [0, 0.01], [[0, 0], [0, 0]], [1, 1])
        self.assertEqual(
            shadow(r, r.names, [0, 0.1], [[0, 0], [0, 0.05]], [1, 1]).shape, (2, 2)
        )

    def test_identification(self):
        m = self.model
        m.dof_damping[:] = [0.48, 0.82]
        d = mj.MjData(m)
        u = np.random.default_rng(42).uniform(-0.6, 0.6, (80, 2))
        q = [d.qpos.copy()]
        for a in u:
            d.ctrl[:] = a
            mj.mj_step(m, d, nstep=10)
            q.append(d.qpos.copy())
        result = identify(self.xml, u, q, 10)
        np.testing.assert_allclose(result["damping"], m.dof_damping, atol=1e-4)
        self.assertLess(result["held_after"], 1e-5)

    def test_assets(self):
        blob = trimesh.creation.box().export(file_type="stl")
        h = hashlib.sha256(blob).hexdigest()
        catalog = Catalog(
            self.root,
            dict(
                assets=[
                    dict(
                        id="block",
                        version="1",
                        license="test",
                        tags=["rigid"],
                        sha256=h,
                        format="stl",
                        url="https://example.invalid/a",
                    )
                ]
            ),
        )
        key = catalog.search("rigid")[0]
        with patch(
            "embuddies.assets.fetch",
            side_effect=lambda u, p, n: p.write_bytes(b"corrupt"),
        ):
            with self.assertRaises(ValueError):
                catalog.part(key, "new")
        with patch(
            "embuddies.assets.fetch", side_effect=lambda u, p, n: p.write_bytes(blob)
        ) as requests:
            asset = catalog.part(key, "new")
            self.assertEqual(asset, catalog.part(key, "new", offline=True))
            self.assertEqual(requests.call_count, 1)
        compile_scene(
            dict(bodies=[dict(id="mesh", parts=[asset])]), self.root, self.root
        )

    def test_capture(self):
        from PIL import Image

        Image.fromarray(np.zeros((24, 32, 3), np.uint8)).save(self.root / "c.png")
        Image.fromarray(np.full((24, 32), 1500, np.uint16)).save(self.root / "z.png")
        p = self.root / "input.json"
        p.write_text(
            json.dumps(
                dict(
                    model="aligned_rgbd",
                    size=[32, 24],
                    intrinsics_px=[32, 32, 16, 12],
                    depth_units_m=0.001,
                    frames=[dict(rgb="c.png", depth="z.png")],
                )
            )
        )
        ingest(p, self.root / "streams.h5")
        r = reconstruct(self.root / "streams.h5", self.root, 2, 3)
        self.assertEqual(r["hits"], 6)
        self.assertLess(r["max_center_ray_error_m"], 1e-5)

    def test_pose(self):
        a = np.eye(4)
        b = a.copy()
        b[1, 3] = 0.15
        np.testing.assert_allclose(retarget(a[None], a, b, "numpy")[0], b)
