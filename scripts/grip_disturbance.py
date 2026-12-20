"""Disturbance rejection during a parallel-jaw hold. No training or privileged load input."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from embuddies.cuda_contact_audit import fixture
from embuddies.contact import ContactWorld, pad_shear_ratios

POLICIES = ("fixed","feedback","strong","tactile","delayed","quantized","combined")
PADS = [dict(body="left",quat=[0.,0.,0.,1.]),dict(body="right")]


def tactile_trigger(samples):
    # No truth coordinates, contact identities, friction, clock or applied loads.
    return np.array([r is not None and r>=.5 for r in pad_shear_ratios(samples)])


def evaluate(kind, forces):
    n = len(forces)
    scene = fixture(.8)
    policies = POLICIES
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
            xyz,grip,sensors = [],[],[]
            for d,u,f in zip(data, actions, pulse):
                d.ctrl[:] = u
                d.xfrc_applied[index,1] = f
                mj.mj_step(model,d,nstep=ticks)
                mj.mj_forward(model,d)
                xyz.append(d.xpos[index].copy())
                pair = dict(left=0.,right=0.)
                reaction = np.empty(6)
                wrench = np.zeros((2,6))
                for j,c in enumerate(d.contact):
                    a,b = model.geom_bodyid[c.geom]
                    finger = b if a==index else a if b==index else -1
                    if a not in pads and b not in pads:
                        continue
                    mj.mj_contactForce(model,d,j,reaction)
                    rot = c.frame.reshape(3,3).T
                    force = rot @ reaction[:3]
                    torque = np.cross(c.pos,force) + rot @ reaction[3:]
                    for body,sign in ((a,-1),(b,1)):
                        if body in pads:
                            axis = 0 if pads[body]=="left" else 1
                            wrench[axis,:3] += sign*force
                            wrench[axis,3:] += sign*torque
                    if finger in pads:
                        pair[pads[finger]] += reaction[0]
                wrench[0,[0,1,3,4]] *= -1
                sensors.append(wrench)
                grip.append(list(pair.values()))
            return np.array(xyz),np.array(grip),np.array(sensors)
    else:
        sim = ContactWorld(scene,count,workers=4,cuda=kind=="cuda")
        def step(actions, ticks, pulse):
            w = [dict(payload=[0,f,0,0,0,0]) for f in pulse] if np.any(pulse) else None
            sim.step(actions,ticks,wrenches=w,observe=False)
            sensors = np.asarray(sim.sense(PADS))
            states = sim.observe()  # evaluator and oracle baseline only
            grip = []
            for row in states:
                pair = dict(left=0.,right=0.)
                for c in row["contacts"]:
                    a,b = c["a"][0],c["b"][0]
                    finger = b if a=="payload" else a if b=="payload" else None
                    if finger in pair:
                        pair[finger] += abs(np.dot(c["force"],c["normal"]))
                grip.append(list(pair.values()))
            return np.array([row["bodies"]["payload"]["pos"] for row in states]),np.array(grip),sensors
    zero = np.zeros(count)
    for i in range(51):
        xyz,grip,sensors = step([[i*.002,.019,.019]]*count,10 if i else 200,zero)
    initial = xyz.copy()
    active = np.zeros(count,dtype=bool)
    active[2*n:3*n] = True
    previous = sensors[3*n:].copy()
    readings = []
    reacted = np.full(count,-1)
    trace = [xyz.copy()]
    samples = []
    for k in range(70):
        trigger = np.zeros(count,dtype=bool)
        trigger[n:2*n] = abs(xyz[n:2*n,1]-initial[n:2*n,1])>.0005
        trigger[3*n:4*n] = tactile_trigger(sensors[3*n:4*n])
        # One additional control interval of latency and 0.1 N quantization.
        trigger[4*n:5*n] = tactile_trigger(previous[n:2*n])
        trigger[5*n:6*n] = tactile_trigger(np.round(sensors[5*n:6*n],1))
        trigger[6*n:] = tactile_trigger(np.round(previous[3*n:],1))
        previous = sensors[3*n:].copy()
        readings.append(sensors[3*n:].copy())
        trigger &= ~active
        reacted[trigger] = 5*k
        active |= trigger
        commands = [[.1,c,c] for c in np.where(active,.025,.019)]
        xyz,grip,sensors = step(commands,5,np.tile(forces,len(policies)) if k<10 else zero)
        samples.append(grip)
        trace.append(xyz.copy())
    readings = np.array(readings)
    rows = []
    for i in range(count):
        path = np.array(trace)[:,i]
        normal = np.array(samples)[:,i]
        supported = bool(np.all(normal[-10:]>.01))
        stable = bool(np.all(path[:,2]>.21) and abs(path[:,1]-initial[i,1]).max()<=.01 and supported)
        rows.append(dict(force_N=float(forces[i%n]),policy=policies[i//n],
            observation=("oracle_assisted" if i//n==1 else "sensor_only" if i>=3*n else "open_loop"),
            pad_samples=readings[:,i-3*n].tolist() if i>=3*n else None,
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
    result = dict(interval_ms=5,pulse_ms=50,threshold_m=.21,shear_threshold=.5,normal_floor_N=.1,runs={})
    for kind in ["cpu"]+(["cuda"] if args.cuda else [])+(["mujoco"] if args.reference else []):
        # Keep the same independent trials below the CPU batch size limit.
        batches = [evaluate(kind,chunk) for chunk in np.array_split(forces,2)]
        rows = [r for p in POLICIES for batch in batches for r in batch if r["policy"]==p]
        result["runs"][kind] = rows
        print(kind,[(p,sum(x["held"] for x in rows if x["policy"]==p))
                    for p in POLICIES],flush=True)
        print("stable",[(p,sum(x["stable"] for x in rows if x["policy"]==p),
                round(np.mean([x["mean_pad_N"] for x in rows if x["policy"]==p]),3))
                for p in POLICIES],flush=True)
        assert all(x["held"] for x in rows if x["force_N"]==0)
        if kind=="cuda":
            delta=max(float(np.max(np.abs(np.subtract(a["xyz"],b["xyz"]))))
                      for a,b in zip(rows,result["runs"]["cpu"]))
            print("peak CPU/CUDA deviation (m)",delta,flush=True)
            assert delta<1e-7
            for a,b in zip(rows,result["runs"]["cpu"]):
                if a["pad_samples"] is not None:
                    np.testing.assert_allclose(a["pad_samples"],b["pad_samples"],atol=1e-7,rtol=1e-7)
                    assert a["trigger_ms"]==b["trigger_ms"]
            assert all(a["stable"]==b["stable"] for a,b in zip(rows,result["runs"]["cpu"]))
    # Replay each sensor-only decision from its trace, independently of
    # body poses, commands, intervention times, or the applied disturbance.
    for rows in result["runs"].values():
        for row in rows:
            if row["observation"] != "sensor_only":
                continue
            samples = np.asarray(row["pad_samples"])
            if row["policy"] in ("delayed","combined"):
                samples = np.vstack((samples[:1],samples[:-1]))
            if row["policy"] in ("quantized","combined"):
                samples = samples.round(1)
            normal = samples[:,:,0]
            shear = np.linalg.norm(samples[:,:,1:3],axis=2)
            trigger = (normal>=.1).all(axis=1) & (shear>=.5*normal).any(axis=1)
            first = int(5*np.argmax(trigger)) if trigger.any() else -1
            assert first == row["trigger_ms"], (row["policy"],first,row["trigger_ms"])
    args.output.write_text(json.dumps(result,allow_nan=False))
