"""GPU/CPU comparisons on the same seeded imported robot and physical scenes."""
from copy import deepcopy
from pathlib import Path
import argparse
import json
import os
import time

import numpy as np

from .contact import ContactWorld, compile_contact
from .pick_audit import scenes
from .tabletop import batch


def run(xml, seed=5241, ordinal=0):
    cases=list(scenes(xml,seed))
    # Include a geometric miss and a pressure failure in the same launch.
    miss=deepcopy(cases[0])
    miss["pick"]["bounds"]=[[.27,-.18,.24],[.3,-.16,.32]]
    slip=deepcopy(cases[24])
    slip["pick"]["mode"]="position"
    for scene in cases:
        scene["pick"]["mode"]="adaptive"
    cases.extend([miss,slip])
    _,_,spec=compile_contact(cases[0])
    hulls=[g[9] for g in spec[2] if g[9] is not None]
    probe=ContactWorld(cases[0],cuda=True,ordinal=ordinal)
    device=probe.device
    del probe
    trials={}
    seconds={}
    for backend,dev in [("cpu4",None),("cuda",ordinal)]:
        start=time.perf_counter()
        trials[backend]=batch(cases,4,cuda_device=dev)
        seconds[backend]=time.perf_counter()-start
    rows=[]
    for i,(scene,a,b) in enumerate(zip(cases,trials["cpu4"],trials["cuda"],strict=True)):
        part=scene["bodies"][-1]["parts"][0]
        assert b["physics"]=="emb-cuda" and a["physics"]=="emb-dynamics"
        assert (a["status"],a["success"])==(b["status"],b["success"]),i
        end=b["frames"][-1]
        height_error=abs(end["lift_m"]-a["frames"][-1]["lift_m"])
        assert height_error < .001,(i,height_error)
        if b["success"]:
            assert all(f["bilateral"] and f["lift_m"]>.07 for f in b["frames"][-5:])
        rows.append(dict(index=i,kind=part["kind"],density=part["density"],
                         mode=b["grip_mode"],pixels=b["pixels"],status=b["status"],
                         success=b["success"],cpu_lift=a["frames"][-1]["lift_m"],
                         gpu_lift=end["lift_m"],ticks=end["tick"],error_m=height_error,
                         peak_effort_n=max(abs(f["effort"][7]) for f in b["frames"])))
    assert not rows[30]["success"] and rows[30]["pixels"]==0
    assert not rows[31]["success"] and rows[31]["pixels"]>0
    assert any(r["peak_effort_n"]>1 for r in rows[24:30])
    return dict(seed=seed,device=device,colliders=len(spec[2]),hulls=len(hulls),
                largest_hull=max(len(h[0]) for h in hulls),seconds=seconds,
                ordinary=sum(r["success"] for r in rows[:24]),
                stress=sum(r["success"] for r in rows[24:30]),
                peak_lift_error_m=max(r["error_m"] for r in rows),rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",type=int,default=5241)
    parser.add_argument("--ordinal",type=int,default=0)
    args=parser.parse_args()
    report=run(Path(os.environ["EMB_PANDA_XML"]),args.seed,args.ordinal)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print("CUDA_PICK_OK",{k:v for k,v in report.items() if k!="rows"})
