"""Runs unchanged against both wheel variants, without importing MuJoCo."""
from pathlib import Path
import tempfile
import unittest
import json

import h5py
import numpy as np

from embuddies import World
from embuddies.robot import chain
from embuddies.record import record


def calibration_scene():
    return dict(camera=[0,0,1], axes=[1,0,0,0,1,0], dt=0.001, bodies=[
        dict(id="deck",pos=[0,0,-0.05],parts=[
            dict(id="base",kind="box",size=[2,2,0.1],rgba=[0,0,1,1])]),
        dict(id="object",pos=[0,0,0.4],joint=dict(type="free"),parts=[
            dict(id="ball",kind="sphere",radius=0.1,rgba=[1,0,0,1])])
    ])


class NativeWorldTest(unittest.TestCase):
    def test_sensor_and_snapshot(self):
        w = World.load(calibration_scene())
        self.addCleanup(w.close)
        frame = w.render(11,11,intrinsics=[10,10,5,5])
        self.assertEqual(frame["part_id"][5,5],2)
        self.assertEqual(frame["part_id"][0,0],1)
        self.assertAlmostEqual(frame["depth"][5,5],0.5)
        self.assertAlmostEqual(frame["depth"][0,0],1.)
        np.testing.assert_allclose(frame["normal"][5,5],[0,0,1],atol=1e-6)
        self.assertGreater(frame["rgb"][5,5,0],0)
        self.assertEqual(frame["rgb"][5,5,2],0)
        start = w.snapshot()
        for _ in range(500):
            w.step([])
        self.assertGreater(w.contacts()[0]["force"][2],0)
        self.assertAlmostEqual(w.render(11,11)["depth"][5,5],0.8,places=4)
        w.restore(start)
        restored = w.render(11,11,intrinsics=[10,10,5,5])
        for key in ("rgb","depth","part_id","normal"):
            np.testing.assert_array_equal(frame[key],restored[key])

    def test_branch(self):
        scene = chain(3)
        w = World.load(scene)
        self.addCleanup(w.close)
        first = w.render(128,96)
        start = w.snapshot()
        paths = [[[i/16]*3]*100 for i in range(8)]
        futures = w.branch(start).rollout(paths,100)
        self.assertEqual(w.observe().tick,0)
        self.assertNotEqual(futures[0].qpos,futures[-1].qpos)
        for action in paths[-1]:
            obs = w.step(action)
        self.assertEqual(futures[-1].qpos,obs.qpos)
        self.assertFalse(np.array_equal(w.render(128,96)["part_id"],first["part_id"]))
        with self.assertRaises(ValueError):
            w.step(paths[0][0],until=99)
        w.restore(start)
        with self.assertRaises(ValueError):
            w.step(paths[0][0],epoch=obs.epoch)
        other = World.load(scene)
        self.addCleanup(other.close)
        with self.assertRaises(ValueError):
            other.restore(start)
        w.pause()
        with self.assertRaises(ValueError):
            w.step(paths[0][0])
        w.pause(False)
        self.assertEqual(w.step(paths[0][0]).tick,1)
        w.close()
        with self.assertRaises(ValueError):
            w.observe()

    def test_record(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/"episode.h5"
            scene = Path(d)/"scene.json"
            scene.write_text(json.dumps(calibration_scene()))
            self.assertEqual(record(scene,[[]]*3,out,width=11,height=11,stride=20),3)
            with h5py.File(out) as f:
                np.testing.assert_array_equal(f["tick"][:],[20,40,60])
                np.testing.assert_allclose(f["qpos"][:,2]+f["depth"][:,5,5],0.9,atol=1e-6)
                self.assertEqual(f["action"].shape,(3,0))
                self.assertEqual(f["normal"].shape,(3,11,11,3))
            with self.assertRaises(FileExistsError):
                record(scene,[[]],out)
            with self.assertRaises(ValueError):
                record(scene,[[],[1]],Path(d)/"invalid.h5")
            self.assertFalse((Path(d)/"invalid.h5").exists())
