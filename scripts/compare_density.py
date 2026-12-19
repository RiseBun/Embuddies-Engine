import os,json,copy
from embuddies.pick_audit import scenes
from embuddies.tabletop import batch
cases=list(scenes(os.environ["EMB_PANDA_XML"]))[:24]
output=[]
for density in (300,1000,2700,8000):
 for s in cases:
  s["bodies"][-1]["parts"][0]["density"]=density
 logs=batch(cases)
 rows=[dict(index=i,status=r["status"],success=r["success"],height=r["frames"][-1]["lift_m"],geometry=cases[i]["bodies"][-1]["parts"][0]["kind"],pos=cases[i]["bodies"][-1]["pos"]) for i,r in enumerate(logs)]
 output.append(dict(density=density,results=rows))
 print(density,sum(r['success'] for r in rows),[sum(r['success'] for r in rows[k:k+8]) for k in range(0,24,8)])
with open("matched-density.json","w") as f:json.dump(dict(seed=5241,paired=output),f,indent=2)
