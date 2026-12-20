"""Warm end-to-end timings for the servo stress cases."""
from pathlib import Path
import json
from statistics import median
import sys
from time import perf_counter
from embuddies.contact import ContactWorld
from verify_servo_impact import fixture


def measure(mode, speed, count, cuda):
    world = ContactWorld(fixture(mode, speed, .41, .016), count=count, workers=4, cuda=cuda)
    ctrl = [[1.]*len(world.joints) for _ in range(count)]
    times = []
    for _ in range(12):
        world.reset()
        start = perf_counter()
        result = world.step(ctrl)
        times.append(1000*(perf_counter()-start))
    return dict(device=world.device, count=count, mode=mode, speed=speed,
                ms=median(times[1:]), hits=len(result[0]["contacts"]))


if __name__=="__main__":
    rows = [measure(mode,speed,count,cuda)
            for cuda,count in [(False,128),(True,1024)]
            for mode,speed in [("slide",1),("slide",40),("paired",40),("hinge",40),
                               ("hinge_miss",40),("slide_hull",40)]]
    Path(sys.argv[1]).write_text(json.dumps(rows,indent=2,allow_nan=False))
    for r in rows:
        print(r["device"],r["mode"],r["speed"],round(r["ms"],3),r["hits"])
