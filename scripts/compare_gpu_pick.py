"""Evaluate the identical GPU actions and independent feedback on MuJoCo."""
import argparse
import json
import os
from pathlib import Path
import mujoco
from compare_tabletop import reference
from embuddies.pick_audit import scenes
from embuddies.tabletop import batch


def compare(xml,seed,ordinal):
    if mujoco.__version__ != "3.3.1":
        raise RuntimeError("reference requires MuJoCo 3.3.1")
    cases=list(scenes(xml,seed))
    native=batch(cases,mode="adaptive",cuda_device=ordinal)
    results=[]
    for i,(s,t) in enumerate(zip(cases,native,strict=True)):
        if not t["pixels"]:
            raise ValueError(f"missing depth target for trial {i}")
        results.append(dict(index=i,replay=reference(xml,s,t),
                            feedback=reference(xml,s,t,feedback=True)))
    counts={}
    for name,group in (("ordinary",results[:24]),("stress",results[24:])):
        counts[name]=dict(n=len(group),native=sum(r["replay"]["native"] for r in group),
                          replay=sum(r["replay"]["reference"] for r in group),
                          feedback=sum(r["feedback"]["reference"] for r in group))
    return dict(seed=seed,mode="adaptive",source="emb-cuda",reference=mujoco.__version__,
                counts=counts,results=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",type=int,default=5241)
    parser.add_argument("--ordinal",type=int,default=0)
    args=parser.parse_args()
    data=compare(Path(os.environ["EMB_PANDA_XML"]).resolve(),args.seed,args.ordinal)
    args.output.write_text(json.dumps(data,allow_nan=False,indent=2))
    print("CUDA_PICK_REFERENCE",data["counts"])
