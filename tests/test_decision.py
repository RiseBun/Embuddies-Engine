"""Native asynchronous decisions, including stale control and physical parity."""
from concurrent.futures import ThreadPoolExecutor
import time
import unittest

from embuddies import World
from embuddies.cuda_contact_audit import fixture
from embuddies.robot import chain
from embuddies.rua import advance


class NativeDecision(unittest.TestCase):
    def make(self, scene=None):
        w=World.load(chain(3) if scene is None else scene)
        self.addCleanup(w.close)
        return w

    def test_contact_predictions_match_serial(self):
        scene=fixture(.8)
        w=self.make(scene)
        prefix=[[0.,.019,.019]]*100
        paths=[[[k*.00001*t,.019,.019] for t in range(1,101)] for k in range(8)]
        start=w.snapshot()
        with w.predict(prefix,paths) as ticket:
            for _ in prefix:
                ticket.step()
            predicted=ticket.results()
            self.assertEqual([p.index for p in predicted],list(range(8)))
            self.assertTrue(1<=ticket.workers<=8)
            self.assertEqual(w.observe().tick,100)
            first=ticket.commit(4)
            self.assertEqual(first.tick,101)
            with self.assertRaises(ValueError):
                ticket.commit(4)
        for p,path in zip(predicted,paths):
            ref=self.make(scene)
            contacts=0
            for a in prefix+path:
                state=ref.step(a)
                contacts+=bool(ref.contacts())
                if p.index==4 and state.tick==101:
                    self.assertEqual(first.qpos,state.qpos)
                    self.assertEqual(first.qvel,state.qvel)
            self.assertEqual((p.tick,p.qpos,p.qvel),(200,state.qpos,state.qvel))
            self.assertEqual(p.contact_steps,contacts)
            self.assertGreater(p.peak_impulse,0)
            self.assertGreaterEqual(p.peak_depth,0)
        w.restore(start)
        self.assertEqual(w.observe().tick,0)

    def test_frozen_and_single_use(self):
        w=self.make()
        a=[.1,.2,.3]
        b=[.4,.5,.6]
        ref=self.make()
        with w.predict([a],[[b]]) as d:
            a[0]=b[0]=-1.
            with self.assertRaises(ValueError):
                d.commit(0)
            self.assertEqual(d.step().qpos,ref.step([.1,.2,.3]).qpos)
            with self.assertRaises(ValueError):
                d.step()
            d.results()
            with self.assertRaises(ValueError):
                d.commit(1)
            self.assertEqual(d.commit(0).qpos,ref.step([.4,.5,.6]).qpos)
            with self.assertRaises(ValueError):
                d.commit(0)

    def test_invalidations(self):
        a=[0.,.1,0.]
        for cause in ("pause","restore","step","new","cancel","close"):
            with self.subTest(cause=cause):
                w=self.make()
                d=w.predict([a],[[a]])
                d.step()
                d.results()
                if cause=="pause":
                    w.pause()
                    w.pause(False)
                elif cause=="restore":
                    w.restore(w.snapshot())
                elif cause=="step":
                    w.step(a)
                elif cause=="new":
                    w.predict([a],[[a]]).cancel()
                elif cause=="cancel":
                    d.cancel()
                else:
                    w.close()
                with self.assertRaises(ValueError):
                    d.commit(0)

    def test_concurrent_wait_and_execution(self):
        w=self.make()
        a=[0.,0.,.2]
        with ThreadPoolExecutor(2) as pool, w.predict([a]*20,[[a]*2000]*8) as d:
            pending=[pool.submit(d.results) for _ in range(2)]
            for _ in range(20):
                d.step()
            self.assertEqual(pending[0].result(),pending[1].result())
            self.assertEqual(d.commit(7).tick,21)

    def test_rua_without_python_worker(self):
        w=self.make()
        a=[0.,0.,.2]
        r=advance(w,None,[a]*5,[[a]*20]*8,lambda q:abs(q[0]))
        self.assertEqual((r["runtime"],r["selected"],r["commit_tick"]),("rust",0,6))
        self.assertEqual(r["shared_prefix_steps"],5)
        with self.assertRaises(ValueError):
            advance(w,None,[a],[[a]],lambda q:float("nan"))
        self.assertEqual(w.observe().tick,7)
        with self.assertRaises(ValueError):
            advance(w,None,[a],[[a]],lambda q:0,on_prefix=lambda *_:w.pause())
        self.assertEqual(w.observe().tick,8)

    def test_invalid_input_and_deadline(self):
        w=self.make()
        a=[0.,.1,.2]
        for tails in ([],[[]],[[a]]*65,[[a],[a,a]],[[[1.]]],[[[0.,0.,float("nan")]]]):
            with self.assertRaises(ValueError):
                w.predict([a],tails)
        self.assertEqual(w.observe().tick,0)
        with self.assertRaisesRegex(ValueError,"stale"):
            with w.predict([a],[[a]],ttl=.02) as d:
                d.step()
                d.results()
                time.sleep(.03)
                d.commit(0)
