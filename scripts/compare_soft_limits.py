"""MuJoCo 3.3.1 compliant limit reference for verify_soft_limits.py."""
import json
from pathlib import Path
import sys
import math

import numpy as np
import mujoco as mj


def compare(r):
    kind,m,a,tau=r["kind"],r["mass"],r["angle"],r["tau"]
    xml=f"""<mujoco><compiler angle="radian"/>
    <option gravity="0 0 0" timestep="0.00001" integrator="Euler"/>
    <worldbody><body>
    <inertial mass="1" diaginertia="1 1 1" pos="0 0 0"/>
    <joint type="{kind}" axis="1 0 0" limited="true" range="-.1 .1"/>
    <body><inertial mass="{m}" diaginertia="{m} {m} {m}" pos="0 0 0"/>
    <joint type="{kind}" axis="{math.cos(a)} {math.sin(a)} 0"
           limited="true" range="-.003 .003" solreflimit="{tau} 1"/>
    </body></body></worldbody></mujoco>"""
    model=mj.MjModel.from_xml_string(xml)
    d=mj.MjData(model)
    # Start both drifts from exactly the same post-kick velocity. An
    # extra ulp at a bound can change the first active tick.
    np.testing.assert_allclose(r["initial"][2:],[0.,r["speed"]],rtol=0.,atol=1e-11)
    d.qvel[:]=r["initial"][2:]
    trace=[]
    for k in range(200):
        mj.mj_step(model,d)
        if r["trace"]:
            trace.append([*d.qpos,*d.qvel])
    final=np.array([*d.qpos,*d.qvel])
    delta=np.abs(final-r["final"])
    stop=.003/abs(r["speed"])
    v=m*math.cos(a)*r["speed"]/(1.+m)
    hard=[v*(.002-stop),math.copysign(.003,r["speed"]),v,0.]
    previous=np.abs(final-hard)
    return dict(final=final.tolist(),position_error=max(delta[:2]),speed_error=max(delta[2:]),
                hard_position_error=max(previous[:2]),hard_speed_error=max(previous[2:]),trace=trace)


if __name__=="__main__":
    if mj.__version__!="3.3.1":
        raise RuntimeError(mj.__version__)
    folder=Path(sys.argv[1])
    rows=json.loads((folder/"soft.json").read_text())
    ref=[compare(r) for r in rows]
    (folder/"reference_soft.json").write_text(json.dumps(ref,indent=2,allow_nan=False))
    errors=[max(r[k] for r in ref) for k in ("position_error","speed_error")]
    print("reference soft limits",len(ref),errors)
    if len(ref)!=576 or errors[0]>1e-9 or errors[1]>1e-7:
        raise SystemExit(1)
