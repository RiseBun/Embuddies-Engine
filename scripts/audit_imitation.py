"""Paired validation of the native demonstration learner. Does not require a wheel."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess as sp
import time

EX = Path(__file__).resolve().parents[1] / "examples"
N = 128


def evaluate(path, family_scenes):
    rows = []
    for i in range(N):
        folder = path / f"episode-{i:06}"
        scene = (folder/"scene.json").read_bytes()
        assert family_scenes.setdefault(i, scene) == scene
        traj = [json.loads(x) for x in (folder/"states.jsonl").read_bytes().splitlines()]
        assert len(traj) == 61 and traj[0]["stride"] == 20 and traj[0]["dt"] == .001
        heights = [(r["qpos"][5]-traj[0]["qpos"][5])*1000 for r in traj]
        held = all(heights[k] > 70 and traj[k]["part_steps"][0] == 0 and
                   all(traj[k]["part_steps"][j] > 0 for j in (3,4)) for k in range(36,41))
        force = [sum(abs(r["part_impulse"][j][0]) for j in (3,4))/.04 for r in traj[1:]]
        released = all(r["part_steps"][3:5] == [0,0] for r in traj[-5:])
        rows.append(dict(held=held, released=released, height_mm=heights, normal_n=force,
                         mean_n=statistics.mean(force[:40])))
    return dict(held=sum(x["held"] for x in rows),released=sum(x["released"] for x in rows),
                mean_n=statistics.mean(x["mean_n"] for x in rows), rows=rows)


def check(binary, root):
    root.mkdir()
    def cli(*args):
        return json.loads(sp.check_output([binary,*args],cwd=root,
                          env=dict(os.environ, EMB_PYTHON=str(root/"absent"))))
    family = json.loads((EX/"transfer.json").read_bytes())
    family["variations"] = [
        dict(body="payload",part="payload_shape",field="density",min=300,max=8000),
        dict(body="payload",part="payload_shape",field="friction",min=.015,max=1.),
        dict(body="payload",visual="housing",field="rgba",
             min=[.15,.12,.08,1],max=[.95,.82,.94,1])]
    (root/"base.json").write_text(json.dumps(family))
    family["variations"][0].update(min=1000,max=9500)
    for body in family["bodies"]:
        if body["id"] in ("left","right"):
            body["parts"][0]["friction"] = .4
    (root/"shift.json").write_text(json.dumps(family))
    expert = ["--actions",EX/"transfer-actions.json","--stride","20","--servo",EX/"transfer-servo.json"]
    opts = ["--episodes",str(N),"--workers","4"]
    cli("episodes","base.json","demos",*opts,"--seed","73",*expert)
    sensors = ["--sensor","left","left_shape","--sensor","right","right_shape"]
    t = time.perf_counter()
    model = cli("imitate","demos","touch",*sensors)
    duration = time.perf_counter()-t
    assert model == cli("imitate","demos","repeat",*sensors)
    cli("imitate","demos","joint")
    report = dict(model=model,training_s=duration, suites={})
    for split, name, seed in [("test","base",8071),("fresh","base",54132),("ood","shift",54132)]:
        suite = {}
        scenes = {}
        for strategy,flags in [
            ("mean",["--actions","touch/mean.json","--stride","20"]),
            ("joint",["--imitation","joint"]),
            ("touch",["--imitation","touch"]),
            ("expert",expert)]:
            out = split+"-"+strategy
            cli("episodes",name+".json",out,*opts,"--seed",str(seed),*flags)
            result = evaluate(root/out,scenes)
            print(split,strategy,result["held"],result["released"],round(result["mean_n"],3),flush=True)
            suite[strategy] = result
        report["suites"][split] = suite
    cli("episodes","base.json","serial","--episodes",str(N),"--workers","1","--seed","8071",
        "--imitation","touch")
    assert (root/"serial/complete.json").read_bytes()==(root/"test-touch/complete.json").read_bytes()
    # Compare matched training sizes. Do not use any held-out trajectories as labels.
    cli("episodes","base.json","extra",*opts,"--seed","503",*expert)
    family["variations"][0].update(min=300,max=10500)
    for body in family["bodies"]:
        if body["id"] in ("left","right"):
            body["parts"][0]["friction"] = .32
    (root/"extra-low.json").write_text(json.dumps(family))
    cli("episodes","extra-low.json","low",*opts,"--seed","503",*expert)
    for name,extra in [("same","extra"),("diverse","low")]:
        report[name] = cli("imitate","demos",name,*sensors,"--add",extra)
        assert report[name]["demos"] == 2*N
    for split, name in [("blind","base"),("blind_ood","shift")]:
        scenes = {}
        suite = {}
        for strategy in ("touch","same","diverse","expert"):
            out = split+"-"+strategy
            flags = expert if strategy=="expert" else ["--imitation",strategy]
            cli("episodes",name+".json",out,*opts,"--seed","134981",*flags)
            result = evaluate(root/out,scenes)
            print(split,strategy,result["held"],result["released"],round(result["mean_n"],3),flush=True)
            suite[strategy] = result
        report["suites"][split] = suite
    (root/"audit.json").write_text(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    check(args.binary.resolve(),args.out.resolve())
