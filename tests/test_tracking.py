"""Differential check against the original Python loop with the same policy RNG."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
import numpy as np
from embuddies._native import RustPpo, RustPolicy, tracking_rollout
from embuddies.contact import ContactReach
from embuddies.dynamics import IndependentReach, CudaReach
from embuddies.robot import chain


def compare(contacts, cuda, repeats=1):
    n, d, h = 8, 3, 32
    rng = np.random.default_rng(80)
    goals = rng.uniform(-.7, .7, (n, d))
    gain = rng.uniform(.7, 1.4, (n, d))
    bias = rng.uniform(-.3, .3, (n, d))
    with TemporaryDirectory() as root:
        p = Path(root, "robot.json")
        p.write_text(json.dumps(chain(d, .15)))
        files = [p] * n
        sim = ContactReach(files, cuda=cuda) if contacts else (CudaReach if cuda else IndependentReach)(files)
        try:
            def trial(native, seed):
                trainer = RustPpo(d, n, h, seed)
                obs = sim.reset(goals)
                batch = sim.batch._batch if contacts else sim.batch
                args = (sim.center.tolist(), sim.scale.tolist(), sim.goal.ravel().tolist(),
                        sim.decimation, h, .28, (gain.ravel().tolist(), bias.ravel().tolist()))
                t = perf_counter()
                if native:
                    reward, tail, pos = tracking_rollout(batch, trainer, *args)
                else:
                    reward, tail = 0., []
                    for tick in range(h):
                        u = np.reshape(trainer.act(obs.ravel().tolist(), .28), (n, d))
                        obs, r, hit = sim.step(np.clip(u * gain + bias, -1., 1.))
                        trainer.reward(r.tolist())
                        reward += r.astype(float).mean() / h
                        if tick >= h - 5:
                            tail.extend(hit.tolist())
                    pos = obs[:, :d].ravel()
                elapsed = perf_counter() - t
                stats = trainer.update(.003)
                state = trainer.checkpoint()
                policy = RustPolicy(state)
                obs = sim.reset(goals)
                if native:
                    batch = sim.batch._batch if contacts else sim.batch
                    final = tracking_rollout(batch, policy, *args)[2]
                else:
                    for _ in range(h):
                        u = np.reshape(policy.predict(obs.ravel().tolist()), (n, d))
                        obs = sim.step(np.clip(u * gain + bias, -1., 1.))[0]
                    final = obs[:, :d].ravel()
                return elapsed, (reward, bytes(tail), list(pos), stats, state, list(final))

            times = []
            for i in range(repeats):
                # Alternate order to reduce first-run bias.
                a, b = [trial(mode, 7+i) for mode in ([True, False] if i%2 else [False, True])]
                if i%2:
                    a, b = b, a
                assert a[1] == b[1], [j for j,(x,y) in enumerate(zip(a[1],b[1])) if x!=y]
                times.append([a[0], b[0]])
            old, new = np.median(times, axis=0)
            return dict(contacts=contacts,cuda=cuda,worlds=n,horizon=h,repeats=repeats,
                        old_ms=old*1000,rust_ms=new*1000,ratio=old/new)
        finally:
            sim.close()


class Tracking(unittest.TestCase):
    def test_differential(self):
        for contacts in [False, True]:
            compare(contacts, False)


if __name__ == "__main__":
    import sys
    rows = [compare(c, gpu, 9) for gpu in ([False, True] if "--cuda" in sys.argv else [False])
            for c in [False, True]]
    print(json.dumps(rows, indent=2))
