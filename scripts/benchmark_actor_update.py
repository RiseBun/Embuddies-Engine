"""Matched one-update timing. Both paths use CUDA simulation and Rust Adam."""
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from embuddies._native import RustPpo, tracking_rollout, actor_rollout
from embuddies.robot import chain
from embuddies.dynamics import CudaReach
from embuddies.contact import ContactReach


def bench(path, n, contact, learner=False):
    env=(ContactReach([path]*n,cuda=True) if contact else CudaReach([path]*n))
    goals=np.random.default_rng(101).uniform(-.7,.7,(n,3))
    durations=[[],[]]
    err=0.
    for repeat in range(6):
        pair=[]
        for gpu in ([False,True] if repeat%2 else [True,False]):
            trainer=RustPpo(3,n,32,repeat+22)
            env.reset(goals)
            batch=env.batch._batch if contact else env.batch
            args=(batch,trainer,[0.]*3,[1.]*3,goals.ravel().tolist(),10,32,.22)
            sample=actor_rollout if gpu or learner else tracking_rollout
            start=time.perf_counter()
            out=sample(*args)
            mid=time.perf_counter()
            loss=trainer.update_cuda(batch,.003) if gpu and learner else trainer.update(.003)
            end=time.perf_counter()
            if repeat:
                durations[gpu].append([(mid-start)*1000,(end-mid)*1000,(end-start)*1000])
            pair.append((bytes(out[1]),np.r_[out[0],out[2],loss,trainer.critic_weights(),np.frombuffer(trainer.checkpoint()[9:],"<f8")]))
        a,b=pair
        assert a[0]==b[0]
        np.testing.assert_allclose(a[1],b[1],rtol=1e-8,atol=1e-8)
        err=max(err,float(np.max(np.abs(a[1]-b[1]))))
    med=np.median(durations,axis=1)
    env.close()
    return dict(compare="optimizer" if learner else "actor",worlds=n,contacts=contact,samples=durations,median=med.tolist(),
                max_abs_delta=err,ratio=med[0,2]/med[1,2])


if __name__=="__main__":
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"scene.json"
        path.write_text(json.dumps(chain(3,.15)))
        rows=[]
        for n,c in [(128,True),(1024,False)]:
            row=bench(path,n,c,"--learner" in sys.argv)
            print({k:v for k,v in row.items() if k!="samples"},flush=True)
            rows.append(row)
        Path(sys.argv[1]).write_text(json.dumps(rows,indent=2))
