"""Long-horizon limit reversals with a separate effort for every replica."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from verify_stops import fixture, LIMIT
from embuddies.contact import ContactWorld


def run(cuda, effort):
    count=len(effort)
    scene = fixture("slide",3.,0.)
    w = ContactWorld(scene,count=count,workers=4,cuda=cuda)
    control = [[0.,0.]]*count
    start = w.snapshot()
    # Force the internal axis only. No external generalized force acts
    # on the base. Its conjugate momentum must stay constant.
    def cycle():
        rows = []
        for k in range(64):
            result = w.step(control,8,efforts=(effort*(-1)**k).tolist())
            assert all(r["tick"]==8*(k+1) for r in result)
            rows.append([r["qpos"]+r["qvel"] for r in result])
        return np.array(rows)
    t = time.perf_counter()
    data = cycle()
    elapsed = time.perf_counter()-t
    w.restore(start)
    assert np.array_equal(data,cycle())
    p = np.abs(4*data[:,:,2]+3*data[:,:,3]).max()
    excursion = np.abs(data[:,:,1]).max()
    hits = np.sum(np.abs(data[:,:,1])==LIMIT)
    assert np.isfinite(data).all() and p<1e-9 and excursion<=LIMIT and hits>=count
    return data,dict(device=w.device,seconds=elapsed,momentum_error=float(p),
                     sampled_stops=int(hits),replay=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--count",type=int,default=128)
    a=cli.parse_args()
    if not 1<=a.count<=4096:
        cli.error("count must be 1..4096")
    rng=np.random.default_rng(1207)
    loads=rng.uniform(8.,80.,(a.count,1))*rng.choice([-1.,1.],(a.count,1))
    effort=np.hstack([np.zeros_like(loads),loads])
    batches=[run(False,effort[i:i+256]) for i in range(0,a.count,256)]
    cpu=np.concatenate([x for x,_ in batches],axis=1)
    host=dict(device="cpu",batches=len(batches),seconds=sum(h["seconds"] for _,h in batches),
              momentum_error=max(h["momentum_error"] for _,h in batches),
              sampled_stops=sum(h["sampled_stops"] for _,h in batches),replay=True)
    cuda,gpu=run(True,effort)
    delta=float(np.abs(cpu-cuda).max())
    result=dict(count=a.count,steps=512,host=host,gpu=gpu,max_difference=delta)
    print(result)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    if delta>1e-8:
        raise SystemExit(1)
