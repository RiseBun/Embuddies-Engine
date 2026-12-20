"""Disturbance rejection during a parallel-jaw hold. No training or privileged load input."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from embuddies.cuda_contact_audit import fixture
from embuddies.contact import ContactWorld


def evaluate(kind, forces):
    n = len(forces)
    scene = fixture(.8)
    policies = ("fixed","feedback","strong")
    count = len(policies)*n
    if kind == "mujoco":
        import mujoco as mj
        from embuddies import load_model
        from embuddies.scene import compile_scene
        assert mj.__version__ == "3.3.1"
        with TemporaryDirectory() as root:
            compile_scene(scene,Path(root))
            model = load_model(Path(root)/"world.xml")
        assert [model.actuator(i).name for i in range(model.nu)] == ["lift","left","right"]
        assert model.opt.timestep == scene["dt"]
        index = model.body("payload").id
        pads = {model.body(k).id:k for k in ("left","right")}
        data = [mj.MjData(model) for _ in range(count)]
        def step(actions, ticks, pulse):
            xyz,grip = [],[]
            for d,u,f in zip(data, actions, pulse):
                d.ctrl[:] = u
                d.xfrc_applied[index,1] = f
                mj.mj_step(model,d,nstep=ticks)
                mj.mj_forward(model,d)
                xyz.append(d.xpos[index].copy())
                pair = dict(left=0.,right=0.)
                reaction = np.empty(6)
                for j,c in enumerate(d.contact):
                    a,b = model.geom_bodyid[c.geom]
                    finger = b if a==index else a if b==index else -1
                    if finger in pads:
                        mj.mj_contactForce(model,d,j,reaction)
                        pair[pads[finger]] += reaction[0]
                grip.append(list(pair.values()))
            return np.array(xyz),np.array(grip)
    else:
        sim = ContactWorld(scene,count,workers=4,cuda=kind=="cuda")
        def step(actions, ticks, pulse):
            w = [dict(payload=[0,f,0,0,0,0]) for f in pulse] if np.any(pulse) else None
            states = sim.step(actions,ticks,wrenches=w)
            grip = []
            for row in states:
                pair = dict(left=0.,right=0.)
                for c in row["contacts"]:
                    a,b = c["a"][0],c["b"][0]
                    finger = b if a=="payload" else a if b=="payload" else None
                    if finger in pair:
                        pair[finger] += abs(np.dot(c["force"],c["normal"]))
                grip.append(list(pair.values()))
            return np.array([row["bodies"]["payload"]["pos"] for row in states]),np.array(grip)
    zero = np.zeros(count)
    for i in range(51):
        xyz,grip = step([[i*.002,.019,.019]]*count,10 if i else 200,zero)
    initial = xyz.copy()
    active = np.arange(count)>=2*n
    reacted = np.full(count,-1)
    trace = [xyz.copy()]
    samples = []
    for k in range(70):
        # Observe only lateral displacement at the previous control boundary.
        # This simulates ideal object tracking, not a real force sensor.
        slip = abs(xyz[:,1]-initial[:,1])
        trigger = (np.arange(count)>=n) & ~active & (slip>.0005)
        reacted[trigger] = 5*k
        active |= trigger
        commands = [[.1,c,c] for c in np.where(active,.025,.019)]
        xyz,grip = step(commands,5,np.tile(forces,len(policies)) if k<10 else zero)
        samples.append(grip)
        trace.append(xyz.copy())
    rows = []
    for i in range(count):
        path = np.array(trace)[:,i]
        normal = np.array(samples)[:,i]
        supported = bool(np.all(normal[-10:]>.01))
        stable = bool(np.all(path[:,2]>.21) and abs(path[:,1]-initial[i,1]).max()<=.01 and supported)
        rows.append(dict(force_N=float(forces[i%n]),policy=policies[i//n],
            stable=stable,bilateral_final_50ms=supported,mean_pad_N=float(normal.mean()),
            trigger_ms=int(reacted[i]),held=bool(np.all(path[:,2]>.21)),
            peak_slip_mm=float(abs(path[:,1]-initial[i,1]).max()*1000),xyz=path.tolist()))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--cuda",action="store_true")
    parser.add_argument("--reference",action="store_true")
    args = parser.parse_args()
    forces = np.arange(-32,33,dtype=float)
    result = dict(interval_ms=5,pulse_ms=50,threshold_m=.21,oracle_assisted=True,runs={})
    for kind in ["cpu"]+(["cuda"] if args.cuda else [])+(["mujoco"] if args.reference else []):
        rows = evaluate(kind,forces)
        result["runs"][kind] = rows
        print(kind,[(p,sum(x["held"] for x in rows if x["policy"]==p))
                    for p in ("fixed","feedback","strong")],flush=True)
        print("stable",[(p,sum(x["stable"] for x in rows if x["policy"]==p),
                round(np.mean([x["mean_pad_N"] for x in rows if x["policy"]==p]),3))
                for p in ("fixed","feedback","strong")],flush=True)
        assert all(x["held"] for x in rows if x["force_N"]==0)
        if kind=="cuda":
            delta=max(float(np.max(np.abs(np.subtract(a["xyz"],b["xyz"]))))
                      for a,b in zip(rows,result["runs"]["cpu"]))
            print("peak CPU/CUDA deviation (m)",delta,flush=True)
            assert delta<1e-7
            assert all(a["stable"]==b["stable"] for a,b in zip(rows,result["runs"]["cpu"]))
    args.output.write_text(json.dumps(result,allow_nan=False))
