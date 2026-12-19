import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from embuddies import World
from embuddies.robot import chain
from embuddies.record import record


def surface():
    return dict(body="link0", name="shell", color=[.6,.4,.3], format="obj",
                scale=[1,1,1], pos=[0,0,.035], quat=[1,0,0,0], finish="coat",
                data=b"v 0 -.03 0\nv .16 -.03 0\nv .08 .03 0\nf 1 2 3\n")


class CameraTest(unittest.TestCase):
    cfg = dict(width=93, height=81, origin=[0,0,.7], intrinsics=[180,180,46,40],
               axes=[[1,0,0],[0,-1,0],[0,0,-1]])

    def test_frozen_contact_rows(self):
        from embuddies.contact import ContactWorld
        batch=ContactWorld(chain(1),count=3)
        start=batch.snapshot()
        rows=batch._batch.camera_rows([2,0,2])
        self.assertEqual(len(rows),3)
        batch.step([[.4],[0.],[-.4]],steps=10)
        self.assertEqual(rows.tick,0)
        self.assertEqual(batch._batch.camera_rows([1]).tick,10)
        batch.restore(start)
        self.assertEqual(batch._batch.camera_rows([1]).tick,0)
        for ids in ([],[-1],[3],[True],[1]*257):
            with self.assertRaises(ValueError):
                batch.render(indices=ids)
        batch.release_camera()

    def test_batch_guards(self):
        w=World.load(chain(1))
        self.addCleanup(w.close)
        self.assertIsNone(w.camera_stats())
        for args in (dict(poses=[[0.]]),dict(poses=[],cuda_device=0),
                     dict(poses=[[0.,0.]],cuda_device=0),dict(cuda_device=-1)):
            with self.assertRaises(ValueError):
                w.render(**self.cfg,**args)
        self.assertIsNone(w.camera_stats())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"missing.h5"
            with self.assertRaises(ValueError):
                record(chain(1),[[0.]],path,batch_size=257)
            self.assertFalse(path.exists())

    def test_visual_motion(self):
        w=World.load(chain(1))
        self.addCleanup(w.close)
        proxy=w.render(**self.cfg)
        w.attach_visuals([surface()])
        v=w.render(**self.cfg,visual=True)
        self.assertAlmostEqual(v["depth"][40,46],.465,places=6)
        self.assertEqual(v["part_id"][40,46],2)
        self.assertEqual(v["camera_labels"][1],("link0","shell"))
        self.assertFalse((v["part_id"]==1).any())
        clone=w.replay_view([.8])
        self.addCleanup(clone.close)
        moved=clone.render(**self.cfg,visual=True)
        self.assertNotEqual(moved["part_id"][40,46],2)
        np.testing.assert_array_equal(w.render(**self.cfg)["depth"],proxy["depth"])
        np.testing.assert_array_equal(w.render(**self.cfg,visual=True)["depth"],v["depth"])
        with self.assertRaises(ValueError):
            w.attach_visuals([dict(surface(),data=b"v 0 0 0\nf 1 2 3")])
        with self.assertRaises(ValueError):
            w.attach_visuals([dict(surface(),body="missing")])

    def test_shading_deterministic(self):
        w=World.load(chain(1))
        self.addCleanup(w.close)
        w.attach_visuals([surface()])
        basic=w.render(**self.cfg,visual=True)
        opts=dict(self.cfg,visual=True,shading="studio",shadow_samples=4)
        a=w.render(**opts)
        b=w.render(**opts,workers=6)
        w.attach_visuals([dict(surface(),finish="steel")])
        c=w.render(**opts)
        for k in ("depth","normal","part_id","rgb"):
            np.testing.assert_array_equal(a[k],b[k])
            if k!="rgb":
                np.testing.assert_array_equal(a[k],basic[k])
                np.testing.assert_array_equal(a[k],c[k])
        self.assertFalse(np.array_equal(a["rgb"],c["rgb"]))
        for args in (dict(shading="unknown"),dict(workers=33),dict(shadow_samples=0)):
            with self.assertRaises(ValueError):
                w.render(**args)

    def test_high_quality_preserves_sensor_planes(self):
        w=World.load(chain(1))
        self.addCleanup(w.close)
        base=w.render(**self.cfg)
        quality=dict(self.cfg,shading="studio",shadow_samples=16)
        high=w.render(**quality)
        parallel=w.render(**quality,workers=3)
        for key in ("normal","depth","part_id","rgb"):
            np.testing.assert_array_equal(high[key],parallel[key])
            if key!="rgb":
                np.testing.assert_array_equal(high[key],base[key])
        self.assertTrue(np.any(high["rgb"]!=base["rgb"]))

    def test_record_surfaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"clip.h5"
            record(chain(1),[[.3],[.2]],path,surfaces=[surface()],width=64,height=48,
                   shading="studio",workers=3,shadow_samples=2)
            with h5py.File(path) as h:
                self.assertEqual(json.loads(h.attrs["camera_labels"])[1],["link0","shell"])
                self.assertEqual(h["visuals/0"][:].tobytes(),surface()["data"])
                self.assertEqual(h.attrs["shading"],"studio")
                self.assertEqual(h.attrs["shadow_samples"],2)
                self.assertEqual(h.attrs["renderer"],"emb-camera-v3")
                self.assertEqual(h["contact_force"].shape,(2,1,3))
                self.assertTrue((h["part_id"][:]==2).any())
