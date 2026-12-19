from pathlib import Path
from unittest.mock import patch
import hashlib
import tempfile
import unittest
import numpy as np

from embuddies import _native
from embuddies.assets import Catalog
from embuddies.contact import ContactWorld


class NativeAssets(unittest.TestCase):
    def test_catalog_portable(self):
        data = _native.encode_mesh(_native.primitive("box", [40, 60, 80]), "obj")
        h = hashlib.sha256(data).hexdigest()
        row = dict(id="part",version="1",license="test",format="obj",
                   sha256=h,meters_per_unit=.001,url="https://example.invalid/part")
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Catalog(tmp,dict(assets=[row]))
            with patch("embuddies.assets.fetch",side_effect=lambda url,p,limit:p.write_bytes(data)) as download:
                part = catalog.native_part(("part","1"),"shape")
                again = catalog.native_part(("part","1"),"shape",offline=True)
                self.assertEqual(part,again)
                self.assertEqual(download.call_count,1)
                self.assertEqual(len(list(Path(tmp).iterdir())),1)
                (Path(tmp)/h).write_bytes(b"modified")
                with self.assertRaises(FileNotFoundError):
                    catalog.native_part(("part","1"),"shape",offline=True)
        self.assertNotIn("file",part)
        self.assertEqual(part["asset"]["sha256"],h)
        np.testing.assert_allclose(np.ptp(part["vertices"],axis=0),[.04,.06,.08])
        world = ContactWorld(dict(bodies=[dict(id="prop",parts=[part],joint=dict(type="free"))]))
        self.assertLess(world.step([[]],2)[0]["bodies"]["prop"]["pos"][2],0)

    def test_frame(self):
        rng = np.random.default_rng(42)
        for q in [[0,1,0,0],[0,0,1,0],[0,0,0,1],*rng.normal(size=(60,4))]:
            q = np.asarray(q)/np.linalg.norm(q)
            axes = [_native.compose_pose([0]*3,q,e,[1,0,0,0])[0] for e in np.eye(3)]
            self.assertAlmostEqual(abs(np.dot(q,_native.frame_quat(axes))),1,places=12)
        for bad in (np.zeros((3,3)),np.diag([1,1,-1])):
            with self.assertRaises(ValueError):
                _native.frame_quat(bad)

    def test_hull_containment(self):
        rng = np.random.default_rng(781)
        points = rng.normal(size=(512,3))
        v,f = _native.convex_hull(points)
        a,b,c = np.asarray(v)[f].transpose(1,0,2)
        n = np.cross(b-a,c-a)
        n /= np.linalg.norm(n,axis=1,keepdims=True)
        self.assertLessEqual(np.max(points@n.T-(a*n).sum(1)),1e-10)
        self.assertEqual((v,f),_native.convex_hull(points[::-1]))
        with self.assertRaises(ValueError):
            _native.convex_hull(np.c_[points[:,:2],np.zeros(len(points))])
