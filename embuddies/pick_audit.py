"""Seeded, shape-balanced benchmarks. Run with a local EMB_PANDA_XML."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from .arm_import import import_arm
from .tabletop import tabletop,batch


def scenes(xml,seed=5241):
    rng=np.random.default_rng(seed)
    model=import_arm(xml)
    for density,count in [(300,8),(8000,2)]:
        for kind in ("box","cylinder","sphere"):
            for _ in range(count):
                xy=rng.uniform([.34,-.145],[.55,.145]).tolist()
                size=float(rng.uniform(.032,.056))
                yield tabletop(model,xy,kind,size,density)


def audit(xml,workers,seed=5241):
    cases=list(scenes(xml,seed))
    times=[]
    reference=None
    for count in [1,workers]:
        t=time.perf_counter()
        logs=batch(cases,count)
        times.append(time.perf_counter()-t)
        if reference is not None and reference!=logs:
            raise RuntimeError("serial and parallel traces differ")
        reference=logs
    rows=[]
    for s,r in zip(cases,logs,strict=True):
        prop=s["bodies"][-1]
        p=prop["parts"][0]
        rows.append(dict(kind=p["kind"],pos=prop["pos"],density=p["density"],
                         size=p["size"][0] if p["kind"]=="box" else p["radius"]*2,
                         localization_m=r["localization_m"],status=r["status"],
                         success=r["success"],lift_m=r["frames"][-1]["lift_m"],
                         tick=r["frames"][-1]["tick"]))
    return dict(seed=seed,workers=workers,serial_seconds=times[0],parallel_seconds=times[1],
                ordinary=sum(r["success"] for r in rows[:24]),
                stress=sum(r["success"] for r in rows[24:]),trials=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--seed",type=int,default=5241)
    args=cli.parse_args()
    report=audit(os.environ["EMB_PANDA_XML"],args.workers,args.seed)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print({k:v for k,v in report.items() if k!="trials"})
