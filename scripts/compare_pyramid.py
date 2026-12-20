"""Compare native pyramidal contacts against an unmodified paired sweep."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import fixture


def replay(rows, mu, cuda):
    scene = fixture(mu)
    for body in scene["bodies"]:
        body["parts"][0]["friction"] = mu
    scene["contact_response"] = dict(time_constant=.02, damping_ratio=1., cone="pyramid")
    sim = ContactWorld(scene, len(rows), workers=4, cuda=cuda)
    start = time.perf_counter()
    for i in range(51):
        u = [[.002*i, r["command_m"], r["command_m"]] for r in rows]
        if i == 1:
            snap = sim.snapshot()
        states = sim.step(u, 10 if i else 200)
        if i == 1:
            sim.restore(snap)
            sim.step(u, 3)
            assert sim.step(u, 7) == states
    for r, s in zip(rows, states, strict=True):
        r["pyramid_gpu" if cuda else "pyramid_cpu"] = s["bodies"]["payload"]["pos"][2]
    return time.perf_counter() - start


def main(path):
    baseline = json.loads(path.read_bytes())
    assert baseline["version"] == "3.3.1" and baseline["steps"] == 700
    rows = baseline["rows"]
    elapsed = []
    for mu in (.2, .8):
        block = [r for r in rows if r["mu"] == mu]
        np.testing.assert_array_equal([r["command_m"] for r in block], np.linspace(.012,.027,31))
        elapsed.append([replay(block, mu, cuda) for cuda in (False, True)])
    def column(key):
        return np.array([r[key] for r in rows])
    cpu, gpu, ref = map(column, ("pyramid_cpu","pyramid_gpu","mujoco"))
    np.testing.assert_allclose(cpu, gpu, atol=1.e-7, rtol=0.)
    th = baseline["threshold_m"]
    def stats(z):
        err = abs(z-ref)*1000
        return dict(agreement=int(np.sum((z>th)==(ref>th))), mae_mm=float(err.mean()),
                    max_mm=float(err.max()), median_mm=float(np.median(err)))
    result = dict(device=baseline["device"], version=baseline["version"], rows=rows,
                  seconds_cpu_gpu=elapsed, rigid=stats(column("cuda")), pyramid=stats(gpu),
                  parity=float(abs(cpu-gpu).max()))
    path.with_name("pyramid.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["device"],result["rigid"],result["pyramid"],result["parity"])
    assert len(rows)==62 and result["pyramid"]["agreement"] >= result["rigid"]["agreement"]
    assert result["pyramid"]["mae_mm"] < result["rigid"]["mae_mm"]


if __name__=="__main__":
    main(Path(sys.argv[1]))
