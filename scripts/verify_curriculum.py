"""Paired native training audit. Run from outside the repository on an installed wheel."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

for package in ("mujoco", "isaaclab", "warp", "bpy"):
    sys.modules[package] = None
from embuddies import _native
from embuddies.learn import network, run
from embuddies.dynamics import IndependentReach
from embuddies.contact import ContactReach
from embuddies.tensor_reach import TensorReach

assert not _native.HAS_MUJOCO
device = sys.argv[1]
gpu = device == "cuda"
torch.set_num_threads(1)
seed = 7
rows = np.random.default_rng(3).uniform(-1, 1, (17, 21)).astype("<f4")
q, v, g = np.split(rows, 3, axis=1)
r, ok = _native.score_reach(rows.tobytes(), 7)
np.testing.assert_allclose(r, -((q-g)**2 + .02*v*v).mean(axis=1), atol=1e-6)
np.testing.assert_array_equal(ok, np.max(abs(q-g), axis=1)<.1)
for data in (rows.tobytes()[:-1], np.full_like(rows, np.nan).tobytes()):
    try:
        _native.score_reach(data, 7)
        raise AssertionError("invalid observation accepted")
    except ValueError:
        pass


@torch.no_grad()
def replay(path, n, contacts):
    scene = path/"arm4"/"scene.json"
    paths = [scene]*n
    if gpu:
        env = TensorReach(paths, contacts=contacts)
    else:
        env = (ContactReach if contacts else IndependentReach)(paths)
    try:
        def t(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)

        _, gain, bias = _native.ReachCurriculum(n, 3, 1, seed).stress()
        gain, bias = t(gain), t(bias)
        targets = np.random.default_rng(seed+10000).uniform(-.7, .7, (n, 3))
        policy = network(3, 3).to(device)
        policy.load_state_dict(torch.load(path/"policy.pt", map_location=device, weights_only=True)["policy"])
        result = []
        for stress in [False, True]:
            x = env.reset(targets)
            hits = []
            for _ in range(32):
                u = policy(t(x)).tanh()
                if stress:
                    u = (u*gain + bias).clamp(-1, 1)
                x, _, hit = env.step(u if gpu else u.numpy())
                hits.append(t(hit))
            result.append(dict(held5=int(torch.stack(hits[-5:]).bool().all(0).sum()),
                               mae=float(np.abs(t(x).cpu().numpy()[:,:3]-targets).mean())))
        return result
    finally:
        env.close()


record = []
with tempfile.TemporaryDirectory() as folder:
    for mode, n, updates, contacts in [("bc", 32, 12, True), ("ppo", 128, 32, False)]:
        pair = []
        for adaptive in (False, True):
            path = Path(folder)/f"{mode}-{adaptive}"
            run(path, 3, updates, seed, mode, device, worlds=n, contacts=contacts,
                cuda_physics=gpu, independent=not gpu, curriculum=adaptive)
            r = json.loads((path/"report.json").read_bytes())
            assert r["steps"] == n*32*updates and r["after"]["mae"] < r["before"]["mae"]
            nominal, stress = replay(path, n, contacts)
            assert nominal == r["after"]
            if adaptive:
                c = r["curriculum"]
                assert len(c["history"]) == updates and stress == c["stress_after"]
                assert c["group_worlds"] == [n] if contacts else c["group_worlds"] == [n//4]*4
                for row in c["history"]:
                    assert sum(row["held5"])+row["timeouts"] == n
                if mode == "bc":
                    assert max(c["levels"]) > 0
            else:
                assert "curriculum" not in r
            r["replayed_stress"] = stress
            pair.append(r)
        assert pair[0]["before"] == pair[1]["before"]
        assert pair[0]["eval_sha256"] == pair[1]["eval_sha256"]
        record.append(pair)

Path(sys.argv[2]).write_text(json.dumps(record, indent=2))
print("CURRICULUM_OK", device, [[(r["after"]["held5"],r["replayed_stress"]["held5"]) for r in p] for p in record])
