import unittest
import numpy as np
from embuddies.dynamics import Dynamics
from embuddies.contact import ContactWorld


def slide(name,x,axis,coupled=None):
    j=dict(type="slide",range=[.01,.08],home=.03,axis=axis,
           kp=1000.,kd=1.,effort=.5,damping=0.)
    if coupled:
        j["coupled"]=coupled
    return dict(id=name,pos=[x,0,0],joint=j,
                inertial=dict(mass=1.,com=[0]*3,tensor=np.eye(3).tolist()),
                parts=[dict(kind="box",size=[.01]*3,id=name+"pad")])


class NativeDrives(unittest.TestCase):
    def test_limits_coupling_and_reset(self):
        s=dict(dt=.001,bodies=[slide("a",0,[1,0,0]),slide("b",.2,[-1,0,0],"a")])
        w=ContactWorld(s,8,4)
        self.assertEqual(w.observe()[0]["qpos"],[.03,.03])
        views=w.step([[.08,.01]]*8)
        self.assertTrue(all(v==views[0] for v in views))
        np.testing.assert_allclose(views[0]["qvel"],[.0005,.0005],atol=1e-14)
        self.assertEqual(w.reset()[0]["qpos"],[.03,.03])
        s["bodies"][1]["joint"]["home"]=0
        with self.assertRaises(ValueError):
            ContactWorld(s)

    def test_inverse_and_jacobian(self):
        b=slide("a",0,[0,0,1])
        s=dict(bodies=[dict(id="base",pos=[1,2,3],parts=[]),dict(b,parent="base")])
        dyn=Dynamics(s)
        result=dyn.evaluate("a",[.04],acc=[2])
        np.testing.assert_allclose(result["effort"],[11.81])
        np.testing.assert_allclose(result["position"],[1,2,3.04])
        np.testing.assert_allclose(result["jacobian"].ravel(),[0,0,1,0,0,0])
        with self.assertRaises(ValueError):
            dyn.evaluate("a",[np.nan])

    def test_feedforward_and_epoch(self):
        from embuddies import World
        w=World.load(dict(dt=.001,bodies=[slide("a",0,[1,0,0])]))
        self.addCleanup(w.close)
        snap=w.snapshot()
        for bad in ([],[1,2],[np.nan],[np.inf]):
            with self.assertRaises(ValueError):
                w.step([.03],effort=bad)
            self.assertEqual(w.observe().tick,0)
        saturated=w.step([.03],effort=[20.])
        self.assertAlmostEqual(saturated.qvel[0],.0005)
        w.restore(snap)
        with self.assertRaises(ValueError):
            w.step([.03],effort=[.25],epoch=0)
        self.assertAlmostEqual(w.step([.03],effort=[-.25]).qvel[0],-.00025/1.001)

    def test_effort_alignment(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from embuddies.record import record
        import h5py
        with TemporaryDirectory() as tmp:
            scene=dict(dt=.001,bodies=[slide("a",0,[1,0,0])])
            out=Path(tmp)/"test.h5"
            for bad in ([],[[.25],[.25]]):
                with self.assertRaises(ValueError):
                    record(scene,[[.03]],out,width=4,height=4,efforts=bad)
                self.assertFalse(out.exists())
            record(scene,[[.03]],out,width=4,height=4,efforts=[[.25]])
            with h5py.File(out) as h:
                self.assertEqual(h["effort"][0,0],.25)
                self.assertAlmostEqual(h["qvel"][0,0],.00025/1.001)

    def test_effort_futures(self):
        from embuddies import World
        w=World.load(dict(dt=.001,bodies=[slide("a",0,[1,0,0])]))
        self.addCleanup(w.close)
        start=w.snapshot()
        paths=[[[.03]]*10 for _ in range(8)]
        effort=[[[.02*i]]*10 for i in range(8)]
        branches=w.branch(start)
        for invalid in [effort[:-1],effort[:7]+[[[np.nan]]*10],effort[:7]+[[]]]:
            with self.assertRaises(ValueError):
                branches.rollout(paths,10,efforts=invalid)
        result=branches.rollout(paths,10,efforts=effort)
        self.assertEqual(w.observe().tick,0)
        self.assertEqual(len({r.qpos for r in result}),8)
        for k,future in enumerate(result):
            w.restore(start)
            for a,f in zip(paths[k],effort[k]):
                o=w.step(a,effort=f)
            self.assertEqual(future.qpos,o.qpos)
