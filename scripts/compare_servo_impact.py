"""Check first contact for servo fixtures with MuJoCo 3.3.1 at 1 us.

Feed the post-kick joint speed directly. This checks geometry and drift to
first contact only, independently of servo gains and post-impact response.
"""
import json
import math
from pathlib import Path
import sys

import mujoco as mj
from verify_servo_impact import fixture


def vec(v):
    return " ".join(str(x) for x in v)


def check(row):
    mode = row["mode"]
    hinge = mode.startswith("hinge")
    scene = fixture(mode, row["speed"], row["angle"], row["offset"])
    wall, *jaws = scene["bodies"]
    part = wall["parts"][0]
    assets = ""
    if part["kind"] == "mesh":
        verts = " ".join(map(vec, part["vertices"]))
        assets = f'<mesh name="stop" vertex="{verts}"/>'
        geo = 'type="mesh" mesh="stop"'
    else:
        geo = f'type="box" size="{vec(x/2 for x in part["size"])}"'
    xml = f'<geom pos="{vec(wall["pos"])}" quat="{vec(part["quat"])}" {geo}/>'
    for body in jaws:
        j = body["joint"]
        tip = body["parts"][0]
        size = {"sphere":".003", "box":".003 .003 .003", "cylinder":".003 .004"}[tip["kind"]]
        xml += f"""<body pos="{vec(body["pos"])}" quat="{vec(body["quat"])}">
        <joint type="{j["type"]}" axis="{vec(j["axis"])}"/>
        <geom type="{tip["kind"]}" size="{size}" pos="{vec(tip.get("pos",[0,0,0]))}"/>
        </body>"""
    dt = 1e-6
    model = mj.MjModel.from_xml_string(
        f'<mujoco><option gravity="0 0 0" timestep="{dt}"/><asset>{assets}</asset>'
        f'<worldbody>{xml}</worldbody></mujoco>')
    data = mj.MjData(model)
    # Coupled fingers move symmetrically until first contact.
    data.qvel[:] = row["speed"] * (10 if hinge else 1)
    for k in range(1001):
        mj.mj_step1(model, data)
        if data.ncon or k == 1000:
            break
        mj.mj_step2(model, data)
    contact = bool(data.ncon)
    x = .1*math.sin(data.qpos[0]) if hinge else float(data.qpos[0])
    err = abs(x-row["goal"])
    native = row["results"][0]["q"][0]
    delta = abs(x-(.1*math.sin(native) if hinge else native))
    ok = contact != mode.endswith("miss") and err <= dt*row["speed"]+1e-9
    return dict(contact=contact, tick=k if contact else None, x=x, error_m=err,
                native_difference_m=delta, ok=ok)


def main(path):
    if mj.__version__ != "3.3.1":
        raise RuntimeError(mj.__version__)
    rows = json.loads((path/"servo.json").read_text())
    result = [check(row) for row in rows]
    out = dict(version=mj.__version__,dt=1e-6,rows=result)
    (path/"servo_reference.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    bad = [(row,r) for row,r in zip(rows,result) if not r["ok"]]
    print("servo reference",len(rows),len(bad),bad[:1])
    if bad or len(result)!=192:
        raise SystemExit(1)


if __name__=="__main__":
    main(Path(sys.argv[1]))
