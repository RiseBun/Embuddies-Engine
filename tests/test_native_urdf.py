"""Native URDF load and branch isolation, including with MuJoCo unavailable."""
from pathlib import Path
import unittest

import numpy as np

from embuddies import World
from embuddies.arm_import import import_arm

ROBOT = Path(__file__).resolve().parents[1] / "examples/inspection.urdf"


class UrdfWorld(unittest.TestCase):
    def test_fixed_attachments(self):
        scene = import_arm(ROBOT)
        self.assertEqual(scene["urdf"]["joints"], ["yaw", "extension"])
        base, beam, slider = scene["bodies"]
        self.assertEqual(base["id"], "base")
        np.testing.assert_allclose(beam["pos"], [0, .04, .12], atol=1e-12)
        np.testing.assert_allclose(beam["inertial"]["com"], [.12, .008, 0], atol=1e-12)
        self.assertEqual(slider["parent"], "beam")
        np.testing.assert_allclose(slider["pos"], [.2, .09, 0], atol=1e-12)
        self.assertEqual(slider["joint"]["type"], "slide")

    def test_independent_futures(self):
        world = World.load(ROBOT)
        self.addCleanup(world.close)
        self.assertEqual(world.backend, "rust")
        self.assertEqual(world.joints, ("beam", "slider"))
        snap = world.snapshot()
        commands = [[[.08*(i-4), .01*i]]*100 for i in range(8)]
        predicted = world.branch(snap, count=8).rollout(commands, steps=100)
        self.assertEqual(len(set(p.qpos for p in predicted)), 8)
        self.assertEqual(world.observe().tick, 0)
        for plan, outcome in zip(commands, predicted):
            world.restore(snap)
            for action in plan:
                end = world.step(action)
            np.testing.assert_allclose(outcome.qpos, end.qpos, rtol=0, atol=1e-12)

    def test_visual_layers(self):
        from embuddies.scene import edit_native
        scene = import_arm(ROBOT.with_name("inspection-visual.urdf"))
        beam = scene["bodies"][1]
        shaft = next(x for x in beam["visuals"] if x["id"]=="shaft")
        np.testing.assert_allclose(shaft["pos"], [.2, .068, 0], atol=1e-12)
        self.assertEqual(shaft["replaces"], ["payload_g0"])
        def edit(value):
            return edit_native(scene, dict(ops=[dict(op="visual", body="beam",
                                                part="shell", value=value)]))[0]
        for invalid in [dict(friction=2), dict(rgba=[2,0,0,1]), dict(finish="unknown"),
                        dict(scale=0), dict(quat=[0,0,0,0])]:
            with self.assertRaises(ValueError):
                edit(invalid)
        a = World.load(scene)
        self.addCleanup(a.close)
        b = World.load(edit(dict(rgba=[1,0,0,1],finish="satin")))
        self.addCleanup(b.close)
        for _ in range(25):
            self.assertEqual(a.step([.3,.04]).qpos,b.step([.3,.04]).qpos)
        vis = a.render(visual=True)
        new = b.render(visual=True)
        self.assertFalse(np.array_equal(vis["rgb"],new["rgb"]))
        for key in ("part_id","depth","normal"):
            np.testing.assert_array_equal(vis[key],new[key])
        np.testing.assert_array_equal(a.render()["rgb"], b.render()["rgb"])
        self.assertEqual(vis["camera_labels"][:len(a.labels)],a.labels)
        self.assertTrue(all(slot==0 or slot>len(a.labels) for slot in np.unique(vis["part_id"])))

    def test_open_visual_and_partial_override(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"model.urdf"
            path.with_name("panel.obj").write_text("v 0 0 0\nv .2 0 0\nv 0 .1 0\nf 1 2 3\n")
            path.write_text(ROBOT.read_text().replace('<link name="beam">','''<link name="beam">
              <visual name="panel"><geometry><mesh filename="panel.obj"/></geometry></visual>'''))
            scene=import_arm(path)
        world=World.load(scene)
        self.addCleanup(world.close)
        frame=world.render(visual=True)
        slots={frame["camera_labels"][i-1] for i in np.unique(frame["part_id"]) if i}
        self.assertIn(("beam","panel"),slots)
        self.assertNotIn(("beam","beam_g0"),slots)
        self.assertIn(("beam","payload_g0"),slots)

    def test_urdf_dataset_embeds_surfaces(self):
        import h5py
        import json
        import tempfile
        from embuddies.record import record
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.h5"
            record(ROBOT.with_name("inspection-visual.urdf"), [[.25,.04]], path, stride=5)
            with h5py.File(path) as h:
                self.assertEqual(h.attrs["schema"],"embuddies.native.v3")
                self.assertEqual(h.attrs["visual_source"],"scene_json")
                self.assertEqual(h["contact_force"].shape,(1,4,3))
                world = World.load(json.loads(h["scene_json"][:].tobytes()))
                self.addCleanup(world.close)
                view = world.replay_view(h["qpos"][0].tolist())
                self.addCleanup(view.close)
                frame = view.render(160,120,visual=True)
                np.testing.assert_array_equal(frame["part_id"], h["part_id"][0])
                np.testing.assert_array_equal(frame["rgb"], h["rgb"][0])
