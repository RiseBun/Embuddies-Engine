"""Check sustained contact and release; run against an installed native wheel."""
from pathlib import Path
import json
import math
import sys

from embuddies.contact import ContactWorld
from verify_servo_impact import fixture


def check(mode, cuda):
    scene = fixture(mode, 40., .41, .016)
    world = ContactWorld(scene, count=16, workers=4, cuda=cuda)
    n = len(world.joints)
    command = [[1.]*n]*16
    first = world.step(command)
    snap = world.snapshot()
    held = world.step(command, 100)
    world.restore(snap)
    for _ in range(10):
        replay = world.step(command, 10)
    opened = world.step([[-.1]*n]*16)

    def reach(row):
        q = row["qpos"][0]
        return .1*math.sin(q) if mode.startswith("hinge") else q

    if held != replay:
        raise RuntimeError(f"chunked replay mismatch on {mode} {world.device}")
    for a,b,c in zip(first,held,opened,strict=True):
        if (not a["contacts"] or not b["contacts"] or b["tick"]!=101
                or abs(reach(a)-.0125)>1e-7 or abs(reach(a)-reach(b))>1e-7
                or reach(c)>=reach(b)):
            raise RuntimeError(f"hold or release failure on {mode} {world.device}")
    return dict(mode=mode, device=world.device, first=reach(first[0]),
                held=reach(held[0]), release=reach(opened[0]), replay=True,
                worlds=len(held), contacts=len(held[0]["contacts"]))


if __name__=="__main__":
    results = [check(mode,cuda)
               for mode in ("slide","paired","hinge","slide_hull","hinge_hull","cylinder")
               for cuda in (False,True)]
    Path(sys.argv[1]).write_text(json.dumps(results,indent=2,allow_nan=False))
    print("held",len(results),"max drift",max(abs(t["first"]-t["held"]) for t in results))
