import json, unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np, h5py
from embuddies import World
from embuddies.scene import bake, mesh, edit, compile_scene
from embuddies.dataset import Environment, collect
from examples.demo import demo


class EngineTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.scene = demo()
        self.m = compile_scene(self.scene, self.dir)

    def test_edit(self):
        other = edit(self.scene, "slide", "panel", scale=[1.2, 1, 1], rgba=[1, 0, 0, 1])
        m = compile_scene(other, self.dir)
        self.assertGreater(m.body_mass[1], self.m.body_mass[1])
        np.testing.assert_allclose(m.body_mass[2:], self.m.body_mass[2:])
        self.assertNotIn("scale", self.scene["bodies"][0]["parts"][0])
        np.testing.assert_array_equal(m.geom("panel").rgba, [1, 0, 0, 1])

    def test_import_boolean(self):
        block = dict(kind="box", size=[0.1, 0.1, 0.1])
        cutter = dict(kind="box", size=[0.1, 0.1, 0.2], pos=[0.05, 0.05, 0])
        solid = mesh(dict(kind="difference", operands=[block, cutter]), self.dir)
        self.assertAlmostEqual(solid.volume, 0.00075)
        solid.export(self.dir / "test.obj")
        scene = dict(
            bodies=[
                dict(
                    id="piece",
                    pos=[0, 0, 0.3],
                    joint=dict(type="free"),
                    parts=[dict(id="elbow", kind="file", file="test.obj")],
                )
            ]
        )
        m = compile_scene(scene, self.dir, self.dir)
        self.assertGreaterEqual(m.nmesh, 3)
        self.assertAlmostEqual(m.body_mass[1], 0.45, delta=0.04)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            bake(edit(self.scene, "slide", "rail", path=[[0, 0, 1], [0, 0, 0]]))
        with self.assertRaises(ValueError):
            Environment(self.dir, 0).step([30, 1])
        with self.assertRaises(ValueError):
            mesh(dict(kind="file", file="../test.obj"), self.dir)

    def test_branch(self):
        w = World.load(self.dir / "world.xml")
        self.addCleanup(w.close)
        snap = w.snapshot()
        commands = [[[i * 0.02, i * 0.15]] * 100 for i in range(8)]
        results = w.branch(snap, 8).rollout(commands, 100)
        self.assertEqual(w.observe().tick, 0)
        self.assertEqual(len(set(x.qpos[0] for x in results)), 8)
        for res, seq in zip(results, commands):
            w.restore(snap)
            for u in seq:
                o = w.step(u)
            np.testing.assert_allclose(o.qpos, res.qpos, atol=1e-8, rtol=0)

    def test_data(self):
        out = self.dir / "test.h5"
        collect(self.dir, out, 2, seed=41)
        with h5py.File(out) as f:
            for g in f["data"].values():
                o = g["observations"]
                self.assertEqual(len(o["rgb"]), len(g["actions"]) + 1)
                self.assertGreater(np.ptp(o["rgb"][:]), 0)
                self.assertGreater(np.min(o["depth"]), 0)
                self.assertGreater(np.max(o["contact_force"]), 0)
                env = Environment(self.dir, g.attrs["seed"], g.attrs["level"])
                for i, u in enumerate(g["actions"]):
                    r, t, tr = env.step(u)
                    np.testing.assert_allclose(
                        env.d.qpos, o["qpos"][i + 1], atol=1e-10, rtol=0
                    )
                    self.assertAlmostEqual(r, g["rewards"][i])
                self.assertTrue(t)

    def test_timeout(self):
        out = self.dir / "timeout.h5"
        collect(self.dir, out, 1, policy=lambda obs, goal: goal * 0, render=False)
        with h5py.File(out) as f:
            self.assertTrue(f["data/demo_0/truncated"][-1])
            self.assertFalse(f["data/demo_0/terminated"][-1])

    def test_generate(self):
        from embuddies.generate import generate

        for name in ["a", "b"]:
            generate(self.scene, self.dir / name, 2, 42)

        def read(name, i):
            return (self.dir / name / f"world_{i:04d}" / "world.xml").read_bytes()

        self.assertEqual(read("a", 1), read("b", 1))
        self.assertNotEqual(read("a", 1), read("a", 0))
        with self.assertRaises(ValueError):
            generate(
                edit(dict(self.scene, variations=[]), "block", None, pos=[0, 0, -0.02]),
                self.dir / "bad",
                1,
                1,
                attempts=1,
            )
