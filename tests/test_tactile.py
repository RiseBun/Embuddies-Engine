"""Exercise the contact-only API without MuJoCo or target observations."""
import unittest
import numpy as np
from embuddies.contact import ContactWorld, pad_shear_ratios
from embuddies.cuda_contact_audit import fixture

PADS = [dict(body="left",quat=[0.,0.,0.,1.]),dict(body="right")]


def run(test,cuda):
    world = ContactWorld(fixture(.8),2,2,cuda=cuda)
    test.assertEqual(pad_shear_ratios(world.sense(PADS)),[None,None])
    commands = [[0,.019,.019],[0.,0.,0.]]
    test.assertIsNone(world.step(commands,200,observe=False))
    readings = world.sense(PADS)
    test.assertEqual(np.asarray(readings).shape,(2,2,6))
    ratios = pad_shear_ratios(readings)
    test.assertIsNotNone(ratios[0])
    test.assertIsNone(ratios[1])
    for pad in readings[0]:
        test.assertGreater(pad[0],1.)
    snap = world.snapshot()
    world.step(commands,7,wrenches=[dict(payload=[0,7,0,0,0,0]),{}],observe=False)
    forced = world.sense(PADS)
    test.assertGreater(pad_shear_ratios(forced)[0],ratios[0])
    # Independent sum of contact impulses on a named part about a shifted origin.
    origin = [.2,-.3,.05]
    reference = np.zeros(6)
    for hit in world.observe()[0]["contacts"]:
        for label,sign in (("a",-1),("b",1)):
            if hit[label][0]=="left":
                f = np.array(hit["force"])*sign
                reference += np.r_[f,np.cross(np.subtract(hit["point"],origin),f)]
    sample = world.sense([dict(body="left",part="left_shape",origin=origin)])
    np.testing.assert_allclose(sample[0][0],reference,atol=1e-11)
    world.restore(snap)
    test.assertEqual(world.sense(PADS),readings)
    world.reset()
    test.assertEqual(pad_shear_ratios(world.sense(PADS)),[None,None])
    return np.array([readings,forced])


class Tactile(unittest.TestCase):
    def test_sensing(self):
        run(self,False)

    def test_invalid_sensor(self):
        w = ContactWorld(fixture(.8))
        for spec in ([],[dict(body="none")],[dict(body="left",part="right_shape")],
                     [dict(body="left",quat=[1.,1.,0.,0.])],
                     [dict(body="right",target="payload")],
                     [dict(body="right",origin=[0.,np.nan,0.])]):
            with self.assertRaises(ValueError):
                w.sense(spec)
        with self.assertRaises(ValueError):
            pad_shear_ratios([[[1.]*6]*2],floor=0.)


if __name__=="__main__":
    unittest.main()
