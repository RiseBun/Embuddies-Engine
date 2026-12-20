"""Seeded world-frame force pulses. Run against native wheel with MuJoCo 3.3.1."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import fixture


def vector(obs):
    b = obs["bodies"]["payload"]
    return np.array(b["pos"]+b["quat"]+b["velocity"]+b["omega"]+obs["qpos"]+obs["qvel"])


def disturbances(gpu):
    # Gravity, applied forces, and torque about a non-principal world axis.
    m = mj.MjModel.from_xml_string("""
    <mujoco><option timestep="0.00005" integrator="RK4"/>
    <worldbody><body><freejoint/><geom type="box" size=".08 .05 .03" mass="1.92"/>
    </body></worldbody></mujoco>""")
    count = 128
    rng = np.random.default_rng(4117)
    loads = rng.uniform(-1,1,(3,count,6))*[6,6,18,.15,.15,.15]
    loads[1] = 0
    loads[:,0] = 0
    controls = [[] for _ in range(count)]
    data = [mj.MjData(m) for _ in controls]
    for d in data:
        d.qpos[3:] = [.5,.5,-.5,.5]
    target = []
    for batch in loads:
        row = []
        for d,u in zip(data,batch):
            d.xfrc_applied[1] = u
            mj.mj_step(m,d,nstep=800)
            mat = np.empty(9)
            mj.mju_quat2Mat(mat,d.qpos[3:])
            row.append(np.r_[d.qpos,d.qvel[:3],mat.reshape(3,3) @ d.qvel[3:]])
        target.append(np.array(row))
    summary = []
    for dt in (.002,.001,.0005):
        scene = dict(dt=dt,analytic_collisions=True,bodies=[
            dict(id="payload",joint=dict(type="free"),quat=[.5,.5,-.5,.5],
                 parts=[dict(id="brick",kind="box",size=[.16,.10,.06],density=2000)])])
        cpu = ContactWorld(scene,count,workers=4)
        cuda = ContactWorld(scene,count,cuda=True) if gpu else None
        errors = []
        for batch,ref in zip(loads,target):
            w = [dict(payload=u) for u in batch]
            def run(sim):
                return np.stack([vector(s) for s in sim.step(
                    controls,round(.04/dt),wrenches=w)])
            states = run(cpu)
            delta = float(abs(states-run(cuda)).max()) if gpu else None
            if gpu:
                assert delta < 1e-9
            q,r = states[:,3:7],ref[:,3:7]
            angle = 4*np.arcsin(np.minimum(np.linalg.norm(q-r,axis=1),
                                           np.linalg.norm(q+r,axis=1))/2)
            errors.append(dict(position_m=float(abs(states[:,:3]-ref[:,:3]).max()),
                angle_rad=float(angle.max()),velocity_m_s=float(abs(states[:,7:10]-ref[:,7:10]).max()),
                omega_rad_s=float(abs(states[:,10:]-ref[:,10:]).max()),cpu_cuda=delta))
        peak = {k:max(row[k] for row in errors) for k in errors[0] if errors[0][k] is not None}
        print(dt,peak,flush=True)
        assert peak["velocity_m_s"] < 1e-10
        summary.append(dict(dt=dt,peak=peak,pulses=errors))
    for metric in ("angle_rad","omega_rad_s","position_m"):
        values = [x["peak"][metric] for x in summary]
        assert all(y < .55*x for x,y in zip(values,values[1:]))
    return summary


def contact(gpu):
    results = []
    for cone in ("rigid","smooth","pyramid"):
        scene = fixture(.8)
        if cone != "rigid":
            scene["contact_response"] = dict(time_constant=.02,damping_ratio=1.)
            if cone=="pyramid":
                scene["contact_response"]["cone"]="pyramid"
        actions = [[0,.018,.018]]*4
        forces = [{"payload":[i,0,-2*i,0,.01*i,0]} for i in range(4)]
        def run(sim):
            sim.step(actions,100)
            states = sim.step(actions,30,efforts=[[0,0,0]]*4,wrenches=forces)
            assert all(s["contacts"] for s in states)
            return np.stack([vector(s) for s in states])
        a = run(ContactWorld(scene,4,workers=2))
        spread = float(abs(a[0]-a[-1]).max())
        assert spread > 1e-6
        delta = None
        if gpu:
            delta = float(abs(a-run(ContactWorld(scene,4,cuda=True))).max())
            assert delta < 1e-7, (cone,delta)
        results.append(dict(response=cone,spread=spread,cpu_cuda=delta))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--cpu-only",action="store_true")
    args = parser.parse_args()
    assert mj.__version__=="3.3.1"
    result = dict(worlds=128,reference=mj.__version__,seed=4117,
                  free=disturbances(not args.cpu_only),contacts=contact(not args.cpu_only))
    print(result["contacts"])
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False))
