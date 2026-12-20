"""Follow audit_episodes.py on its output directory, once per fresh audit."""
import argparse, json, os, subprocess as sp, time
from pathlib import Path
from embuddies.episodes import pack
from audit_family import audit
parser=argparse.ArgumentParser()
parser.add_argument("binary",type=Path)
parser.add_argument("base",type=Path)
args=parser.parse_args()
binary=args.binary.resolve()
base=args.base.resolve()
ex=Path(__file__).resolve().parents[1]/"examples"
env=dict(os.environ,EMB_PYTHON=str(base/"missing.exe"))
def run(*args):
    start=time.perf_counter()
    doc=json.loads(sp.check_output([binary,*args],cwd=base,env=env))
    return doc,time.perf_counter()-start
def tracking(t):
    name="eval-"+t
    run("episodes",ex/"linear.json",name,"--episodes","32","--policy",t,"--seed","73")
    pack(base/name,base/(name+".h5"))
    return audit(base/(name+".h5"))
run("ppo",ex/"linear.json",ex/"linear.json","short","--worlds","32","--workers","4","--updates","8","--seed","7")
matched=tracking("short")
print(matched,flush=True)
before=tracking("training")
print(before,flush=True)
ppo,secs=run("ppo",ex/"linear.json",ex/"linear.json","trained","--worlds","32","--workers","4","--updates","240","--seed","7")
after=tracking("trained")
print(after,secs,flush=True)
family=json.loads((base/"family.json").read_text())
family["variations"][0]["max"]=8000
(base/"pressure.json").write_text(json.dumps(family,indent=2))
def measure(label,jobs):
    return run("episodes","pressure.json",label,"--episodes","128","--seed","73","--workers",str(jobs),
               "--actions",ex/"transfer-actions.json","--stride","20")
one,s=measure("serial128",1)
four,p=measure("parallel128",4)
assert (base/"serial128/complete.json").read_bytes()==(base/"parallel128/complete.json").read_bytes()
rows=[]
for i in range(128):
    folder=base/"parallel128"/f"episode-{i:06}"
    obj=json.loads((folder/"scene.json").read_text())["bodies"][1]["parts"][0]
    trajectory=[json.loads(x) for x in (folder/"states.jsonl").read_bytes().splitlines()]
    height=[(r["qpos"][5]-.14)*1000 for r in trajectory]
    held=all(height[k]>70 and all(trajectory[k]["part_steps"][j]>0 for j in [3,4]) and
             trajectory[k]["part_steps"][0]==0 for k in range(36,41))
    rows.append(dict(index=i,density=obj["density"],friction=obj["friction"],hold_mm=height[40],held=held))
print(sum(r["held"] for r in rows),s,p,flush=True)
(base/"study.json").write_text(json.dumps(dict(matched=matched,before=before,after=after,training_s=secs,serial_s=s,parallel_s=p,rows=rows),indent=2))
