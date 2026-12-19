import unittest
import numpy as np
from embuddies import _native
from embuddies.dynamics import mechanism, Articulations
from embuddies.robot import chain


class BatchDrives(unittest.TestCase):
    def test_effort_transaction(self):
        spec=mechanism(chain(3))[1]
        cpu=Articulations([spec]*2,2)
        u=[[0.]*3]*2
        initial=cpu.observe()
        for bad in ([],[[1.]*3,[0.]],[[0.]*3,[0.,float("nan"),0.]]):
            with self.assertRaises(ValueError):
                cpu.step(u,5,bad)
            self.assertEqual(cpu.observe(),initial)
        a,b=cpu.step(u,5,[[0.]*3,[.1,0.,0.]])
        self.assertNotEqual(a,b)
        self.assertEqual(initial,cpu.reset())

    def test_cuda_model_validation(self):
        m=Articulations([mechanism(chain(i))[1] for i in (2,3)],1)
        for indices in ([],[3],[0,1]):
            with self.assertRaises(ValueError):
                m.cuda(indices=indices)
        for ids in ([],[3],[0,1]):
            with self.assertRaises(ValueError):
                m.resident(indices=ids)
        if not _native.HAS_CUDA_KERNEL:
            with self.assertRaisesRegex(RuntimeError,"kernel absent"):
                m.cuda(indices=[0])
