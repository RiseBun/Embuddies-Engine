"""Compare rigid slider stops with MuJoCo compliant limit trajectories.

Input is the output directory of verify_stops.py. Both use the same
post-kick initial speed. MuJoCo gets 200 fine steps per native drift.
"""
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

DT = 1.e-5
LIMIT = .003


def model(mass, angle, tau):
    return mj.MjModel.from_xml_string(f"""<mujoco>
    <option gravity="0 0 0" timestep="{DT}" integrator="Euler"/>
    <worldbody><body>
    <inertial mass="1" diaginertia="1 1 1" pos="0 0 0"/>
    <joint type="slide" axis="1 0 0" limited="false"/>
    <body><inertial mass="{mass}" diaginertia="{mass} {mass} {mass}" pos="0 0 0"/>
    <joint type="slide" axis="{math.cos(angle)} {math.sin(angle)} 0"
           limited="true" range="-.003 .003" solreflimit="{tau} 1"/>
    </body></body></worldbody></mujoco>""")


def compare(row, tau):
    mass,angle,speed = row["mass"],row["angle"],row["speed"]
    m = model(mass,angle,tau)
    data = mj.MjData(m)
    data.qvel[1] = speed
    sample = []
    worst = 0.
    peak = 0.
    for k in range(200):
        mj.mj_step(m,data)
        p = (1+mass)*data.qvel[0] + mass*math.cos(angle)*data.qvel[1]
        worst = max(worst,abs(p-mass*math.cos(angle)*speed))
        peak = max(peak,abs(data.qpos[1])-LIMIT)
        if mass==3 and angle==0 and speed==3:
            sample.append([data.time,*data.qpos,*data.qvel])
    actual = row["measured"]["cpu"]
    delta = [float(x-y) for x,y in zip([*data.qpos,*data.qvel],actual)]
    if worst>1.e-8 or not np.isfinite(delta).all():
        raise ValueError((mass,angle,speed,delta,worst))
    return dict(mass=mass,angle=angle,speed=speed,tau=tau,excess_m=peak,
                momentum_error=worst,reference_minus_native=delta,trace=sample)


def main(folder):
    if mj.__version__!="3.3.1":
        raise RuntimeError(mj.__version__)
    native=json.loads((folder/"stops.json").read_text())
    results=[]
    for tau in [.02,.0002,.00004]:
        subset=[compare(r,tau) for r in native if r["kind"]=="slide" and abs(r["speed"])>1.5]
        if len(subset)!=96:
            raise ValueError("incomplete input")
        results.extend(subset)
        print(tau,"mean abs base position delta mm",
              1000*np.mean([abs(r["reference_minus_native"][0]) for r in subset]),
              "peak limit excess mm",1000*max(r["excess_m"] for r in subset))
    (folder/"soft_stops.json").write_text(json.dumps(dict(dt=DT,version=mj.__version__,rows=results),
                                                     indent=2,allow_nan=False))


if __name__=="__main__":
    main(Path(sys.argv[1]))
