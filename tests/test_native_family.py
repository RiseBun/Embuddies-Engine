import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from embuddies import World
from embuddies.dataset import collect
from embuddies.generate import generate


def scene():
    return dict(
        bodies=[
            dict(id="carriage", pos=[0,0,.1], parts=[dict(id="p", kind="box", size=[.08]*3)],
                 joint=dict(type="slide", axis=[1,0,0], range=[0,.3], kp=120, damping=18)),
            dict(id="ground", pos=[0,0,-.025], parts=[dict(id="table", kind="box", size=[1,1,.05])]),
            dict(id="prop", pos=[-.2,0,.05], joint=dict(type="free"),
                 parts=[dict(id="ball", kind="sphere", radius=.04)])],
        variations=[dict(body="carriage", part="p", field="density", min=300, max=500)],
        task=dict(goal=[.1], horizon=4, tolerance=.01, decimation=10))


class Family(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.batch = self.root / "batch"
        self.out = self.root / "episodes.h5"

    def test_transient(self):
        s = scene()
        s["bodies"][2].update(pos=[.4, 0, .05], velocity=[1.5, 0, 0])
        w = World.load(s)
        self.addCleanup(w.close)
        snap = w.snapshot()
        span = w.control_interval([.1], 80, until=79, effort=[.03])
        self.assertFalse(w.contacts())
        self.assertGreater(span.impulse[2][2], 0)
        self.assertTrue(0 < span.active_steps[2] < 80)
        self.assertEqual(span.first[0], None)
        w.restore(snap)
        total = np.zeros((3,3))
        active = []
        for i in range(80):
            end = w.step([.1], effort=[.03])
            if w.contacts():
                active.append(i)
            for c in w.contacts():
                total[w.labels.index(c["a"])] -= c["impulse"]
                total[w.labels.index(c["b"])] += c["impulse"]
        self.assertEqual(span.first[2], min(active))
        self.assertEqual(span.active_steps[2], len(active))
        np.testing.assert_array_equal(span.impulse, total)
        self.assertEqual(span.end.qpos, end.qpos)
        self.assertEqual(span.end.qvel, end.qvel)
        from embuddies.record import record
        record(s, [[.1]], self.out, stride=80, efforts=[[.03]])
        with h5py.File(self.out) as f:
            np.testing.assert_array_equal(f["part_impulse"][0], total)
            self.assertEqual(f["part_first"][0,2], min(active))
            self.assertEqual(f["part_steps"][0,2], len(active))
            self.assertFalse(f["contact_force"][0].any())

    def test_interval_guards(self):
        w = World.load(scene())
        self.addCleanup(w.close)
        snap = w.snapshot()
        w.restore(snap)
        start = w.observe()
        for kwargs in (dict(until=8), dict(epoch=start.epoch-1), dict(effort=[np.nan])):
            with self.assertRaises(ValueError):
                w.control_interval([.1], 10, **kwargs)
        for steps in (0, True, 100001):
            with self.assertRaises(ValueError):
                w.control_interval([.1], steps)
        w.pause()
        with self.assertRaises(ValueError):
            w.control_interval([.1], 10)
        w.pause(False)
        self.assertEqual(w.observe().tick, start.tick)
        self.assertEqual(w.observe().qpos, start.qpos)
        with w.predict([[.1]], [[[.2]]]) as ticket:
            with self.assertRaises(ValueError):
                w.control_interval([.1], 10, until=8)
            ticket.step()
            ticket.results()
            w.control_interval([.1], 2)
            with self.assertRaises(ValueError):
                ticket.commit(0)

    def test_position_forks(self):
        from embuddies.dataset import NativeEnvironment
        s = scene()
        env = NativeEnvironment(s, 0, .25)
        self.addCleanup(env.world.close)
        env.step([.05])
        paths = [[[x]]*5 for x in (0., .2, .3, .1, .25, .23, .08, .075)]
        start = env.world.observe()
        trials = env.evaluate(paths, workers=4)
        self.assertEqual(trials, env.evaluate(paths, workers=1))
        self.assertEqual(env.propose(workers=4), env.propose(workers=1))
        with self.assertRaises(ValueError):
            env.evaluate(paths + [[[.4]]])
        self.assertEqual(env.world.observe().qpos, start.qpos)
        self.assertEqual(env.world.observe().tick, start.tick)
        self.assertEqual(env.n, 1)
        self.assertEqual(env.next_level, .25)
        for path, row in zip(paths, trials):
            w = World.load(env.scene)
            try:
                w.control_interval([.05], 10)
                total = 0.
                for n, action in enumerate(path, 1):
                    x = w.control_interval(action, 10).end
                    error = abs((x.qpos[0]-.1)/.1)
                    total -= error
                    if error <= .01 or n == 3:
                        break
                self.assertAlmostEqual(row.cumulative_reward, total)
                self.assertEqual(row.steps, n)
                self.assertEqual(row.joints, x.qpos[:1])
                self.assertEqual(row.success, error <= .01)
                self.assertEqual(row.truncated, error > .01)
            finally:
                w.close()
        self.assertNotIn("home", s["bodies"][0]["joint"])
        env.world.restore(env.world.snapshot())
        with self.assertRaisesRegex(ValueError, "stale"):
            env.step([.1])

    def test_position_boundaries(self):
        from embuddies.dataset import NativeEnvironment
        s = scene()
        s["task"].update(horizon=1, tolerance=2.)
        env = NativeEnvironment(s, 0, .75)
        self.addCleanup(env.world.close)
        with self.assertRaises(ValueError):
            env.step([float("nan")])
        self.assertEqual(env.n, 0)
        self.assertEqual(env.world.observe().tick, 0)
        self.assertEqual(env.step([.1])[1:], (True, False))
        self.assertEqual(env.next_level, 1.)
        with self.assertRaisesRegex(ValueError, "finished"):
            env.propose()
        with self.assertRaisesRegex(ValueError, "finished"):
            env.step([.1])
        s["task"]["goal"] = [.35]
        with self.assertRaisesRegex(ValueError, "reachable"):
            NativeEnvironment(s, 0, 0.)

    def test_settling(self):
        from embuddies.dataset import NativeEnvironment
        s = scene()
        s["task"].update(goal=[0.], hold_steps=2, velocity_tolerance=[.001])
        env = NativeEnvironment(s, 0, 0)
        self.addCleanup(env.world.close)
        self.assertFalse(env.step([0.])[1])
        self.assertTrue(env.evaluate([[[0.]]])[0].success)
        self.assertFalse(env.step([.1])[1])
        self.assertFalse(env.step([0.])[1])
        self.assertEqual(env.step([0.])[1:], (False, True))
        s["task"].update(goal=[.1], tolerance=10., hold_steps=1, velocity_tolerance=[0.])
        env = NativeEnvironment(s, 0, 0)
        self.addCleanup(env.world.close)
        self.assertFalse(env.step([.1])[1])
        for bad in [[], [-.1], [float("nan")]]:
            s["task"]["velocity_tolerance"] = bad
            with self.assertRaisesRegex(ValueError, "velocity"):
                NativeEnvironment(s, 0, 0)

    def test_shooting_data(self):
        generate(scene(), self.batch, 1, 1, backend="rust")
        collect(self.batch, self.out, episodes=2, render=False, policy="shooting")
        with h5py.File(self.out) as f:
            for d in f["data"].values():
                self.assertEqual(d.attrs["task_runtime"], "rust.position.v1")
                self.assertEqual(d["proposal_returns"].shape, (len(d["actions"]), 8))
                for i, idx in enumerate(d["proposal_index"]):
                    flags = d["proposal_success"][i]
                    values = d["proposal_returns"][i]
                    self.assertEqual(idx, max(range(8), key=lambda j: (flags[j], values[j])))
                self.assertEqual(d.attrs["next_level"], .25 if d.attrs["success"] else 0.)

    def test_replay(self):
        s = scene()
        first = generate(s, self.batch, 2, 12, backend="rust")
        self.assertEqual(first, generate(s, self.root / "again", 2, 12, backend="rust"))
        self.assertFalse((self.batch / "world_0000/world.xml").exists())
        collect(self.batch, self.out, 3)
        with h5py.File(self.out) as f:
            self.assertEqual(f.attrs["backend"], "rust")
            for i in range(3):
                d = f[f"data/demo_{i}"]
                self.assertEqual(d.attrs["world_index"], i % 2)
                w = World.load(json.loads(d["scene.json"][()]), backend="rust")
                try:
                    obs = d["observations"]
                    self.assertEqual(obs["rgb"].shape, (5,120,160,3))
                    np.testing.assert_array_equal(obs["tick"], np.arange(5)*10)
                    np.testing.assert_allclose(obs["contact_force"][:].sum(axis=1), 0, atol=1e-10)
                    self.assertGreater(max(obs["ncon"]), 0)
                    for n, u in enumerate(d["actions"], 1):
                        for _ in range(10):
                            w.step(u.tolist())
                        np.testing.assert_allclose(w.observe().qpos, obs["qpos"][n], atol=1e-12, rtol=0)
                    np.testing.assert_array_equal(w.render(160,120)["part_id"], obs["part_id"][-1])
                finally:
                    w.close()
        with self.assertRaises(FileExistsError):
            collect(self.batch, self.out)

    def test_reject_overlap(self):
        s = scene()
        s["bodies"][2]["pos"] = [0,0,.11]
        with self.assertRaisesRegex(ValueError, "penetration"):
            generate(s, self.batch, 2, 1, attempts=2, backend="rust")
        self.assertFalse(self.batch.exists())

    def test_bad_policy_and_tampering(self):
        generate(scene(), self.batch, 1, 1, backend="rust")
        with self.assertRaisesRegex(ValueError, "invalid action"):
            collect(self.batch, self.out, policy=lambda *_: [np.nan], render=False)
        self.assertFalse(self.out.exists())
        (self.batch / "world_0000/scene.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "checksum"):
            collect(self.batch, self.out)
        self.assertFalse(self.out.exists())

    def test_curriculum(self):
        s = scene()
        s["task"]["tolerance"] = 2
        generate(s, self.batch, 1, 1, backend="rust")
        collect(self.batch, self.out, 2, render=False)
        with h5py.File(self.out) as f:
            d = f["data/demo_1"]
            self.assertEqual(d.attrs["level"], .25)
            self.assertNotIn("rgb", d["observations"])
            home = json.loads(d["scene.json"][()])["bodies"][0]["joint"]["home"]
            self.assertGreater(home, 0)
            self.assertAlmostEqual(home, d["observations/qpos"][0,0])


if __name__ == "__main__":
    unittest.main()
