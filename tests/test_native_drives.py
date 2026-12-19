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
