"""Offline checks against the standalone wheel, including contact diagnostics."""
import sys
for name in ("torch","mujoco","isaaclab","bpy","warp"):
    sys.modules[name]=None

import json
import math
from pathlib import Path
from embuddies import World, _native
from embuddies.rua import advance
from embuddies.cuda_contact_audit import fixture

assert not _native.HAS_MUJOCO
world=World.load(fixture(.8))
try:
    prefix=[[0.,.019,.019]]*200
    tails=[[[.0002*t,k*.004,k*.004] for t in range(1,401)] for k in range(8)]
    base=world.snapshot()
    result=advance(world,None,prefix,tails,lambda q:-q[5],ttl=30)
    assert result["commit_tick"]==201 and result["runtime"]=="rust"
    selected=result["selected"]
    applied=world.observe()
    for row,tail in zip(result["outcomes"],tails,strict=True):
        world.restore(base)
        peak_impulse=peak_depth=touch=0
        for a in prefix+tail:
            o=world.step(a)
            contacts=world.contacts()
            touch+=bool(contacts)
            for c in contacts:
                peak_impulse=max(peak_impulse,math.hypot(*c["impulse"]))
                peak_depth=max(peak_depth,c["depth"])
            if o.tick==201 and row["index"]==selected:
                assert (o.qpos,o.qvel)==(applied.qpos,applied.qvel)
        assert (o.qpos,o.qvel,o.tick)==(row["qpos"],row["qvel"],row["tick"])
        assert math.isclose(row["peak_impulse"],peak_impulse,abs_tol=1e-12)
        assert (row["peak_depth"],row["contact_steps"])==(peak_depth,touch)
    assert len(result["outcomes"])==8
    assert max(o["qpos"][5] for o in result["outcomes"])-min(o["qpos"][5] for o in result["outcomes"])>.03
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2))
    print("RUST_DECISION_OK",selected,result["workers"],result["steps_during_rollout"],
          [round(o["qpos"][5],5) for o in result["outcomes"]])
finally:
    world.close()
