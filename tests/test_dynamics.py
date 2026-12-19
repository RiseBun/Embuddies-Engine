import unittest
import tempfile
from pathlib import Path
import numpy as np
import mujoco as mj

from embuddies.design import DEFAULT, design
from embuddies.dynamics import mechanism, Articulations
from embuddies.robot import chain, compile_scene
from embuddies import load_model


class Dynamics(unittest.TestCase):
    def compare(self, scene):
        with tempfile.TemporaryDirectory() as d:
            scene["analytic_collisions"] = True
            compile_scene(scene,Path(d))
            m = load_model(Path(d)/"world.xml")
            m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
            data = mj.MjData(m)
            names, spec = mechanism(scene)
            ids = [m.joint(name).id for name in names]
            q, v = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
            sim = Articulations([spec],1)
            err = np.zeros(2)
            for i in range(500):
                u = 0.23*np.sin(i*0.012+np.arange(m.nu))
                data.ctrl[:] = u
                mj.mj_step(m,data)
                tick,x,y = sim.step([u.tolist()],1)[0]
                err = np.maximum(err,[max(abs(data.qpos[q]-x)),max(abs(data.qvel[v]-y))])
            print("500 steps max |dq|, |dv|",names,err)
            self.assertEqual(tick,500)
            self.assertLess(max(err),1e-8)

    def test_serial(self):
        self.compare(chain(5))

    def test_compound(self):
        self.compare(design(DEFAULT))

    def test_tree(self):
        s = chain(3)
        b = s["bodies"]
        b[0]["joint"]["axis"] = [0,1,0]
        b[0]["joint"]["kp"] = 80
        b[2]["parent"] = "link0"
        b[2]["joint"].update(type="slide",axis=[0,0,1],kp=120)
        self.compare(s)

    def test_atomic_parallel(self):
        spec = mechanism(chain(3))[1]
        a,b = [Articulations([spec]*8,w) for w in (1,4)]
        u = [[i/12,0,0] for i in range(8)]
        self.assertEqual(a.step(u,500),b.step(u,500))
        self.assertNotEqual(a.observe()[0],a.observe()[1])
        with self.assertRaises(ValueError):
            b.step(u[:-1]+[[float("nan")]*3],1)
        self.assertEqual(a.observe(),b.observe())
