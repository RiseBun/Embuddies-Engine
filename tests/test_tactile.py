"""Exercise the contact-only API without MuJoCo or target observations."""
import unittest
import numpy as np
from embuddies import _native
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



def rollout(test,cuda):
    world = ContactWorld(fixture(.8),2,2,cuda=cuda)
    commands = [[0,.019,.019],[0.,0.,0.]]
    world.step(commands,200,observe=False)
    sensors = PADS+[dict(body="table",origin=[.3,.2,.1]),dict(body="payload")]
    snap = world.snapshot()
    def force(i):
        return [dict(payload=[0,7 if i==1 else 0,0,0,0,0]),{}]
    def command(i,values):
        return dict(controls=commands,efforts=[[0,0,0]]*2)
    expected = []
    for i in range(6):
        expected.append(world.sense(sensors))
        world.step(commands,17,efforts=[[0,0,0]]*2,wrenches=force(i))
    end = world.observe()
    start = world.restore(snap)

    for fail in (0,1,2,5):
        def stop(i,values):
            if i==fail:
                raise LookupError("interrupted")
            return command(i,values)
        with test.assertRaises(LookupError):
            world.tactile_rollout(sensors,stop,6,17,disturbances=force)
        test.assertEqual(world.observe(),start)

    def bad(i):
        return force(i) if i<5 else [dict(payload=[0,0,0,0,0,1e10]),{}]
    with test.assertRaises((ValueError,RuntimeError)):
        world.tactile_rollout(sensors,command,6,17,disturbances=bad)
    test.assertEqual(world.observe(),start)
    def compare(i,values):
        np.testing.assert_allclose(values,expected[i],rtol=1e-10,atol=1e-10)
        return command(i,values)
    stats = world.tactile_rollout(sensors,compare,6,17,disturbances=force)
    test.assertEqual(stats["sensor_download_bytes"],6*2*4*48 if cuda else 0)
    test.assertEqual(world.observe(),end)
    world.restore(snap)
    # Verify the physical device state immediately after a rollback, before
    # any host synchronization can repair an incorrect buffer swap.
    with test.assertRaises(LookupError):
        world.tactile_rollout(sensors,stop,6,17,disturbances=force)
    world.step(commands,17,efforts=[[0,0,0]]*2,wrenches=force(0))
    np.testing.assert_allclose(world.sense(sensors),expected[1],atol=1e-10)
    return stats


class Tactile(unittest.TestCase):
    def test_rollout(self):
        rollout(self,False)

    @unittest.skipUnless(_native.HAS_CUDA_KERNEL, "CUDA kernels not built")
    def test_cuda_rollout(self):
        rollout(self,True)
        # Cross a 64-bit part-mask boundary and span more than one block.
        scene = fixture(.8)
        for i in range(65):
            scene["bodies"][0]["parts"].append(dict(id=f"far{i}",kind="box",
                pos=[10+i,0,0],size=[.2,.2,.2],density=500))
        world = ContactWorld(scene,1,cuda=True)
        controls = [[0,.019,.019]]
        world.step(controls,100,observe=False)
        sensors = PADS*128
        expected = world.sense(sensors)
        self.assertGreater(expected[0][-1][0],1.)
        def check(i,values):
            np.testing.assert_allclose(values,expected,atol=1e-10)
            return controls
        world.tactile_rollout(sensors,check,1)
        with self.assertRaises(ValueError):
            world.tactile_rollout(sensors+PADS,check,1)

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
