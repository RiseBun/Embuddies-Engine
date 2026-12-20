"""Paired force-controller comparison on a transfer fixture. Use a new directory."""
import argparse
import json
from pathlib import Path
import subprocess
import statistics

EX = Path(__file__).resolve().parents[1] / "examples"


def compare(binary, root, seed, pyramid):
    root.mkdir()
    family = json.loads((EX/"transfer.json").read_text())
    if pyramid:
        family["contact_response"]=dict(time_constant=.02,damping_ratio=1.,cone="pyramid")
    family["variations"] = [
        dict(body="payload",part="payload_shape",field="density",min=300,max=8000),
        dict(body="payload",part="payload_shape",field="friction",min=.015,max=1.),
        dict(body="payload",visual="housing",field="rgba",
             min=[.15,.12,.08,1],max=[.95,.82,.94,1])]
    (root/"family.json").write_text(json.dumps(family))
    actions = json.loads((EX/"transfer-actions.json").read_text())
    strong = [[a, .030 if b else b, .030 if c else c] for a,b,c in actions]
    (root/"strong.json").write_text(json.dumps(strong))
    medium = [[a, .0232 if b else b, .0232 if c else c] for a,b,c in actions]
    (root/"medium.json").write_text(json.dumps(medium))
    results = {}
    for mode in ("fixed","medium","strong","feedback","serial"):
        cmd=[binary,"episodes","family.json",mode,"--episodes","128","--seed",str(seed),
             "--workers","1" if mode=="serial" else "4","--actions",
             f"{mode}.json" if mode in ("medium","strong") else EX/"transfer-actions.json","--stride","20"]
        if mode in ("feedback","serial"):
            cmd += ["--servo", EX/"transfer-servo.json"]
        subprocess.run(cmd,check=True,cwd=root,stdout=subprocess.DEVNULL)
        if mode=="serial":
            assert (root/"feedback/complete.json").read_bytes()==(root/"serial/complete.json").read_bytes()
            break
        samples=[]
        for i in range(128):
            folder=root/mode/f"episode-{i:06}"
            assert (folder/"scene.json").read_bytes()==(root/"fixed"/folder.name/"scene.json").read_bytes()
            traj=[json.loads(x) for x in (folder/"states.jsonl").read_bytes().splitlines()]
            assert len(traj)==len(actions)+1
            if mode=="feedback":
                for k,(prev,r) in enumerate(zip(traj,traj[1:])):
                    assert r["nominal_action"]==actions[k]
                    for j,sign in enumerate((-1,1)):
                        normal,shear,target,offset=r["feedback"][j]
                        impulse=prev.get("part_impulse",[[0]*3]*5)[3+j]
                        assert abs(normal-max(0,sign*impulse[0]/.02))<1e-8
                        assert abs(shear-(impulse[1]**2+impulse[2]**2)**.5/.02)<1e-8
                        assert abs(r["action"][1+j]-actions[k][1+j]-offset)<1e-10
                        assert abs(offset)<=.011 and target<=30
                        if not actions[k][1+j]:
                            assert offset==target==0
            def held(r):
                return (r["qpos"][5]-traj[0]["qpos"][5]>.07 and r["part_steps"][0]==0
                        and all(r["part_steps"][j]>0 for j in (3,4)))
            force=[abs(r["part_impulse"][j][0])/.02 for r in traj[1:41] for j in (3,4)]
            samples.append(dict(held=all(map(held,traj[36:41])),mean_n=statistics.mean(force),
                                peak_n=max(force),end_mm=1000*(traj[-1]["qpos"][5]-traj[0]["qpos"][5])))
        results[mode]=samples
        print(seed,mode,sum(r["held"] for r in samples),statistics.mean(r["mean_n"] for r in samples),
              max(r["peak_n"] for r in samples),flush=True)
    assert sum(x["held"] for x in results["feedback"])>sum(x["held"] for x in results["fixed"])
    assert statistics.mean(x["mean_n"] for x in results["feedback"])<statistics.mean(x["mean_n"] for x in results["strong"])
    (root/"comparison.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("binary",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--seed",type=int,default=73)
    parser.add_argument("--pyramid",action="store_true")
    args=parser.parse_args()
    compare(args.binary.resolve(),args.out.resolve(),args.seed,args.pyramid)
