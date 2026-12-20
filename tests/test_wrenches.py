"""External wrenches on the independent native contact solver."""
import unittest
import numpy as np
from embuddies.contact import ContactWorld


def scene():
    return dict(dt=.001, analytic_collisions=True, bodies=[
        dict(id="ground", pos=[0,0,-.05],parts=[dict(id="base",kind="box",size=[2,2,.1])]),
        dict(id="load", pos=[0,0,1],joint=dict(type="free"),
             parts=[dict(id="left",kind="box",size=[.1]*3,density=1000,pos=[-.05,0,0]),
                    dict(id="right",kind="box",size=[.1]*3,density=1000,pos=[.05,0,0])])])


def check(test,cuda):
    w = ContactWorld(scene(),count=2,workers=2,cuda=cuda)
    start = w.snapshot()
    a = [[],[]]
    # A 4 N push along Y at x=0.05 m adds 0.2 N m around Z.
    u = [{"load":[0,4,19.62,0,0,.2]},{}]
    result = w.step(a,50,wrenches=u)
    first,second = [r["bodies"]["load"] for r in result]
    np.testing.assert_allclose(first["velocity"],[0,.1,0],atol=1e-12)
    np.testing.assert_allclose(first["omega"],[0,0,1.2],atol=1e-10)
    np.testing.assert_allclose(second["velocity"],[0,0,-.4905],atol=1e-12)
    after = w.step(a)[0]["bodies"]["load"]
    np.testing.assert_allclose(after["velocity"],[0,.1,-.00981],atol=1e-12)
    np.testing.assert_allclose(after["omega"],first["omega"],atol=1e-10)
    w.restore(start)
    for _ in range(50):
        replay = w.step(a,wrenches=u)
    test.assertEqual(result,replay)
    for bad in ([],[{},{"left":[0]*6}],[{},{"ground":[1]*6}],
                [{},{"load":[1]*5}],[{},{"load":[float("nan")]*6}]):
        with test.assertRaises(ValueError):
            w.step(a,wrenches=bad)
        test.assertEqual(w.observe(),result)
    with test.assertRaises((ValueError, RuntimeError)):
        w.step(a,20,wrenches=[{},{"load":[0,0,0,0,0,1e10]}])
    test.assertEqual(w.observe(),result)
    return result


class Wrenches(unittest.TestCase):
    def test_loaded_worlds(self):
        check(self,False)


if __name__ == "__main__":
    unittest.main()
