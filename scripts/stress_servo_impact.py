"""Additional CPU-only impact geometry checks with a fixed sampling seed."""
import json
import math
import random
import sys
from pathlib import Path

from verify_servo_impact import fixture, run


def main(output):
    cases = []
    rng = random.Random(540991)
    for _ in range(480):
        mode = rng.choice(["slide","hinge","paired","hinge_hull","slide_hull","cylinder"])
        speed = rng.uniform(9.,85.)
        angle = rng.uniform(-math.pi,math.pi)
        offset = rng.uniform(.004,speed*.00085)
        scene = fixture(mode,speed,angle,offset)
        result = run(scene,False)
        q = result["q"][0]
        x = .1*math.sin(q) if mode.startswith("hinge") else q
        err = abs(x-(offset-.0035))
        cases.append(dict(mode=mode,speed=speed,angle=angle,offset=offset,error=err,
                          hits=result["hits"]))
    bad = [x for x in cases if x["error"]>1e-7 or not x["hits"]]
    print("extra CPU cases",len(cases),"failed",len(bad),"max m",max(x["error"] for x in cases))
    output.write_text(json.dumps(cases,indent=2,allow_nan=False))
    if bad:
        raise SystemExit(1)


if __name__=="__main__":
    main(Path(sys.argv[1]))
