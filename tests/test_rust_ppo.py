import unittest
import tempfile
from pathlib import Path
import numpy as np

from embuddies._native import RustPpo, RustPolicy
from embuddies.rust_ppo import run


class NativePpo(unittest.TestCase):
    def test_seed_and_batch(self):
        def once():
            p=RustPpo(2,5,4,123)
            initial=p.checkpoint()
            x=np.linspace(-1,1,30).tolist()
            for _ in range(4):
                a=np.asarray(p.act(x,.3)).reshape(5,2)
                p.reward((-np.mean(a*a,axis=1)).tolist())
            self.assertTrue(np.isfinite(p.update(.003)).all())
            with self.assertRaises(ValueError):
                p.update(.003)
            data=p.checkpoint()
            self.assertNotEqual(data,initial)
            saved=RustPolicy(data)
            self.assertEqual(saved.dof,2)
            self.assertEqual(saved.predict(x),sum([saved.predict(row.tolist()) for row in np.array(x).reshape(5,6)],[]))
            with self.assertRaises(ValueError):
                saved.predict([0.,1.])
            with self.assertRaises(ValueError):
                RustPolicy(data+b"!")
            return data
        self.assertEqual(once(),once())

    def test_multi_scene_curriculum(self):
        from embuddies.robot import chain
        import json
        with tempfile.TemporaryDirectory() as root:
            paths=[Path(root,f"{i}.json") for i in range(3)]
            for i,p in enumerate(paths):
                p.write_text(json.dumps(chain(3,.13+.01*i)))
            result=run(Path(root)/"train",train=paths[:2],test_xml=paths[2],worlds=4,updates=2,
                       independent=True,curriculum=True)
            self.assertEqual(result["steps"],256)
            self.assertEqual(result["curriculum"]["groups"],2)
            self.assertEqual(len(result["curriculum"]["history"]),2)
            with self.assertRaises(ValueError):
                run(Path(root)/"train",updates=1)

    def test_gpu_policy_needs_gpu_physics(self):
        with tempfile.TemporaryDirectory() as root:
            for flags in ({},dict(cuda_physics=True,host_exchange=True)):
                with self.assertRaisesRegex(ValueError,"CUDA policy"):
                    run(Path(root)/"invalid",device="cuda",**flags)
            self.assertFalse((Path(root)/"invalid").exists())
