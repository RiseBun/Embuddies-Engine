"""Pre-positioned Panda. Only the finger commands vary after the prefix."""
import sys,os,json
from pathlib import Path
sys.modules["mujoco"]=None
from embuddies import World, _native
from embuddies.arm_demo import bench,lift
assert not _native.HAS_MUJOCO
scene=bench(os.environ["EMB_PANDA_XML"])
reference=lift(scene)
assert reference["success"]
actions=[f["action"] for f in reference["frames"][1:] for _ in range(10)]
prefix=actions[:200]
gaps=[0.,.004,.008,.012,.016,.020,.024,.032]
tails=[[a[:7]+[gap,gap] for a in actions[200:]] for gap in gaps]
w=World.load(scene)
try:
 z=w.observe().qpos[11]
 with w.predict(prefix,tails,ttl=30.) as d:
    for _ in prefix:d.step()
    results=d.results()
    heights=[o.qpos[11]-z for o in results]
    selected=min(range(8),key=lambda i:abs(heights[i]-.08))
    assert d.commit(selected).tick==201
    held=[]
    for a in tails[selected][1:]:
        s=w.step(a)
        touching=set()
        for c in w.contacts():
            x,y=c["a"][0],c["b"][0]
            if "payload" in (x,y) and sum(v*v for v in c["impulse"])>1e-18:
                touching.add(y if x=="payload" else x)
        held.append({"left_finger","right_finger"}<=touching and "post" not in touching and s.qpos[11]-z>.07)
    assert s.qpos==results[selected].qpos and s.qvel==results[selected].qvel
    assert all(held[-50:]) and heights[-1]<.01
    row=dict(gaps=gaps,lift_m=heights,selected=selected,workers=d.workers,rollout_ms=d.rollout_ms,
        overlap=d.steps_during_rollout,held_last50=True,tick=s.tick)
    print(row)
    Path(sys.argv[1]).write_text(json.dumps(row))
finally:
 w.close()
