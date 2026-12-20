"""Paired pressure test. Supply a local EMB_PANDA_XML and an output path."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from embuddies.pick_audit import scenes
from embuddies.tabletop import batch


def audit(xml,seed,density,reference=False):
    cases=list(scenes(xml,seed))[:24]
    for s in cases:
        s["bodies"][-1]["parts"][0]["density"]=density
    rows=[]
    for mode in ("position","constant","adaptive"):
        traces=batch(cases,4,mode=mode)
        subset=[]
        for i,(s,r) in enumerate(zip(cases,traces,strict=True)):
            prop=s["bodies"][-1]
            part=prop["parts"][0]
            frames=r["frames"]
            active=[f for f in frames if f["stage"] in ("lift","hold")]
            record=dict(index=i,kind=part["kind"],xyz=prop["pos"],mode=mode,
                        success=r["success"],status=r["status"],lift_m=frames[-1]["lift_m"],
                        max_shift_m=max(np.linalg.norm(f["shift"]) for f in frames),
                        peak_extra_n=max(abs(f["effort"][7]) for f in frames),
                        mean_normal_n=float(np.mean([f["normal_n"] for f in active])) if active else None)
            if reference:
                from compare_tabletop import reference as evaluate
                record["closed_loop"]=evaluate(xml,s,r,feedback=True)
                record["open_loop"]=evaluate(xml,s,r)
            subset.append(record)
        loads=[r["mean_normal_n"] for r in subset if r["success"]]
        print(seed,density,mode,sum(r["success"] for r in subset),
              "mean pad N on successes",np.mean(loads) if loads else None,flush=True)
        if reference:
            for field in ("closed_loop","open_loop"):
                print(field,sum(r[field]["reference"] for r in subset),flush=True)
        rows.extend(subset)
    return dict(seed=seed,density=density,rows=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--seed",type=int,default=9317)
    cli.add_argument("--density",type=float,default=8000.)
    cli.add_argument("--reference",action="store_true")
    cli.add_argument("--require-force-success", action="store_true",
                     help="Fail on any native constant/adaptive miss in the pressure regression.")
    args=cli.parse_args()
    report=audit(Path(os.environ["EMB_PANDA_XML"]).resolve(),args.seed,args.density,args.reference)
    args.output.write_text(json.dumps(report,allow_nan=False,indent=2))
    if args.require_force_success:
        for mode in ("constant", "adaptive"):
            group = [r for r in report["rows"] if r["mode"] == mode]
            misses = [r["index"] for r in group if not r["success"]]
            if len(group) != 24 or misses:
                raise SystemExit(f"{mode}: {len(group)} trials, failed indices {misses}")
