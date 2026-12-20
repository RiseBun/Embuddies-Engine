"""Compare Rust-held commands with scalar Python dispatch and independent impulse sums."""
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from embuddies import World


def burst():
    scene = dict(bodies=[
        dict(id="plate", pos=[0,0,-.025], parts=[
            dict(id="deck", kind="box", size=[1,1,.05])]),
        dict(id="probe", pos=[.4,0,.05], joint=dict(type="free"), velocity=[1.5,0,0],
             parts=[dict(id="sphere", kind="sphere", radius=.04)])])
    w = World.load(scene)
    try:
        snap = w.snapshot()
        measured = w.control_interval([], 80)
        assert not w.contacts()
        assert 0 < measured.active_steps[1] < 80
        w.restore(snap)
        samples = []
        for tick in range(80):
            state = w.step([])
            impulse = np.zeros(3)
            for c in w.contacts():
                impulse += (1 if c["b"][0] == "probe" else -1)*np.asarray(c["impulse"])
            samples.append(dict(tick=tick+1, x=state.qpos[0], z=state.qpos[2],
                                fz=impulse[2]/w.timestep, contact=bool(w.contacts())))
        active = [i for i, row in enumerate(samples) if row["contact"]]
        assert measured.first[1] == min(active)
        assert measured.active_steps[1] == len(active)
        np.testing.assert_allclose(measured.impulse[1][2],
                                   sum(x["fz"] for x in samples)*w.timestep, atol=1e-12)
        return dict(first_offset=measured.first[1], steps=len(active), dt=w.timestep,
                    impulse=measured.impulse[1], samples=samples)
    finally:
        w.close()


def bench(scene, stride):
    w = World.load(scene)
    try:
        snap = w.snapshot()
        def run(native):
            w.restore(snap)
            start = perf_counter()
            for i in range(1600//stride):
                u = [.25 if i*stride % 400 < 200 else .035]
                if native:
                    w.control_interval(u, stride)
                else:
                    for _ in range(stride):
                        w.step(u)
            return perf_counter()-start, w.observe()

        scalar = []
        held = []
        for i in range(6):
            order = [False, True] if i%2 else [True, False]
            (a, x), (b, y) = [run(k) for k in order]
            assert x.tick == y.tick == 1600 and x.qpos == y.qpos and x.qvel == y.qvel
            if i:
                scalar.append(b if order[0] else a)
                held.append(a if order[0] else b)
        baseline = statistics.median(scalar)
        elapsed = statistics.median(held)
        return dict(stride=stride, ticks=1600, scalar_ms=1000*baseline, native_ms=1000*elapsed,
                    ratio=baseline/elapsed)
    finally:
        w.close()


if __name__ == "__main__":
    scene = json.loads((Path(__file__).resolve().parents[1]/"examples/linear.json").read_bytes())
    result = dict(transient=burst(), timing=[bench(scene, s) for s in (1, 10, 40, 100)])
    print(result["timing"])
    Path(sys.argv[1]).write_text(json.dumps(result, allow_nan=False, indent=2))
