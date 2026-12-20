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
