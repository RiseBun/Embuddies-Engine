"""Reapply recorded targets in MuJoCo. Does not run the controller a second time."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from embuddies.scene import compile_scene


def matched(scene,traj,base):
    from embuddies import World
    response=dict(time_constant=.02,damping_ratio=1.,cone="pyramid")
    w=World.load(dict(scene,contact_response=response),backend="rust")
    try:
        heights=[]
        for r in traj[1:]:
            for _ in range(traj[0]["stride"]):
                w.step(r["action"])
            heights.append(w.observe().qpos[5]-base)
        return np.array(heights)
    finally:
        w.close()


def replay(root, modes):
    assert mj.__version__=="3.3.1"
    results = {}
    for mode in modes:
        rows=[]
        for i in range(128):
            directory=root/mode/f"episode-{i:06}"
            scene=json.loads((directory/"scene.json").read_bytes())
            with TemporaryDirectory() as tmp:
                m=compile_scene(scene,Path(tmp))
            d=mj.MjData(m)
            z=int(m.joint("payload").qposadr[0])+2
            base=d.qpos[z]
            traj=[json.loads(x) for x in (directory/"states.jsonl").read_bytes().splitlines()]
            assert np.isclose(base,traj[0]["qpos"][5]) and m.opt.timestep==traj[0]["dt"]
            native=np.array([r["qpos"][5] for r in traj[1:]])-base
            ref=[]
            for r in traj[1:]:
                d.ctrl[:]=r["action"]
                mj.mj_step(m,d,nstep=traj[0]["stride"])
                assert not d.warning.number.any() and np.isclose(d.time,r["time"])
                ref.append(d.qpos[z]-base)
            ref=np.array(ref)
            pyramid=matched(scene,traj,base)
            rows.append(dict(pyramid=bool(min(pyramid[35:40])>.07),
                             pyramid_mae_mm=float(np.mean(abs(ref-pyramid))*1000),native=bool(min(native[35:40])>.07),reference=bool(min(ref[35:40])>.07),
                             mae_mm=float(np.mean(abs(ref-native))*1000),index=i))
        results[mode]=dict(native=sum(r["native"] for r in rows),reference=sum(r["reference"] for r in rows),
                           pyramid_agreement=sum(r["reference"]==r["pyramid"] for r in rows),
                           pyramid_mae_mm=float(np.mean([r["pyramid_mae_mm"] for r in rows])),
                           agreement=sum(r["reference"]==r["native"] for r in rows),
                           mae_mm=float(np.mean([r["mae_mm"] for r in rows])))
        print(mode,results[mode],flush=True)
        results[mode]["episodes"]=rows
    (root/"comparison-reference.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("--imitation",action="store_true")
    args=ap.parse_args()
    modes=("blind-touch","blind_ood-touch") if args.imitation else ("fixed","medium","strong","feedback")
    replay(args.root,modes)
