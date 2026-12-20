"""Analytic impact checks for native ContactWorld, without a reference engine."""
import argparse
import json
from math import cos, sin
from pathlib import Path

import numpy as np
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import box


def fixture(kind, angle, speed, count, miss):
    c, s = cos(angle), sin(angle)
    q = [cos(angle/2), 0., 0., sin(angle/2)]
    def pos(x, y=0., z=0.):
        return [x*c-y*s, x*s+y*c, z]
    wall = box("wall", pos(0), [.001, .02, .02])
    wall["parts"][0]["quat"] = q
    corner = .0125 if miss else 0.
    obj = box("item", pos(-speed*.0004, corner, corner), [.006]*3,
              joint={"type":"free"}, quat=q, velocity=pos(speed))
    if kind == "sphere":
        part = obj["parts"][0]
        del part["size"]
        part.update(kind=kind, radius=.003)
    obstacles = [box(f"p{i}", [i+1., 0., 0.], [.01]*3) for i in range(count-2)]
    return dict(dt=.001, analytic_collisions=True, bodies=[wall,*obstacles,obj])


def run(spec, angle, cuda):
    world = ContactWorld(spec, count=8, workers=2, cuda=cuda)
    initial = world.snapshot()
    controls = [[] for _ in range(8)]
    rows = world.step(controls)
    assert all(r == rows[0] for r in rows)
    world.restore(initial)
    assert world.step(controls) == rows
    item = rows[0]["bodies"]["item"]
    x = np.dot(item["pos"], [cos(angle),sin(angle),0.])
    return dict(x=float(x), hits=len(rows[0]["contacts"]), device=world.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    records = []
    for kind, miss in [("sphere",False), ("box",False), ("sphere",True)]:
        for count in [2,16]:
            for angle in [0., .41, 1.73, 2.95]:
                for speed in [12., 40., 75.]:
                    scene = fixture(kind,angle,speed,count,miss)
                    expected = speed*.0006 if miss else -.0035
                    results = [run(scene,angle,False)]
                    if not args.cpu_only:
                        results.append(run(scene,angle,True))
                    ok = all(abs(r["x"]-expected)<1e-7 and bool(r["hits"])!=miss for r in results)
                    records.append(dict(kind=kind,miss=miss,count=count,angle=angle,speed=speed,
                                        expected=expected,results=results,ok=ok))
    args.output.write_text(json.dumps(records, indent=2, allow_nan=False))
    bad = [r for r in records if not r["ok"]]
    print("swept cases", len(records), "failed", len(bad), bad[:1])
    if bad and not args.baseline:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
