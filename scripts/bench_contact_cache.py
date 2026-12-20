"""Compare identical contact work with two installed standalone CUDA wheels.

Run outside the source tree with the previous wheel, then the candidate:
    python bench_contact_cache.py old.json
    python bench_contact_cache.py new.json old.json
"""
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

from embuddies import _native
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import fixture


def bench(n):
    scene = fixture(.8)
    scene["contact_response"] = dict(time_constant=.02, damping_ratio=1., cone="pyramid")
    world = ContactWorld(scene,n,cuda=True)
    cmd = [[0.,.017+.0002*(i%16),.017+.0002*(i%16)] for i in range(n)]
    world.step(cmd,2)
    phases = [("close",64),("hold",48),("lift",48)]
    samples = []
    for _ in range(3):
        world.reset()
        run = []
        for label,steps in phases:
            for row in cmd:
                row[0] = .006 if label=="lift" else 0.
            start = time.perf_counter()
            states = world.step(cmd,steps)
            duration = time.perf_counter()-start
            blob = json.dumps(states,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
            assert all(s["contacts"] for s in states)
            run.append(dict(name=label,steps=steps,seconds=duration,
                            state_sha256=hashlib.sha256(blob).hexdigest()))
        samples.append(run)
    hashes = [r["state_sha256"] for r in samples[0]]
    assert all([r["state_sha256"] for r in run]==hashes for run in samples)
    seconds = statistics.median(sum(r["seconds"] for r in run) for run in samples)
    return dict(worlds=n,device=world.device,seconds=seconds,world_steps_s=n*160/seconds,
                hashes=hashes,samples=samples)


if __name__=="__main__":
    assert not _native.HAS_MUJOCO
    data = []
    baseline = json.loads(Path(sys.argv[2]).read_bytes()) if len(sys.argv)>2 else None
    for i,n in enumerate((31,256,1024)):
        item = bench(n)
        data.append(item)
        if baseline:
            old = baseline[i]
            for key in ("worlds","device","hashes"):
                assert item[key]==old[key],(key,n)
            item["speedup"] = old["seconds"]/item["seconds"]
        print(n,item["device"],item["seconds"],item.get("speedup"),flush=True)
        Path(sys.argv[1]).write_text(json.dumps(data,indent=2,allow_nan=False))
