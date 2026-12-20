"""Generate independent MuJoCo reference rollouts and replay on CPU or CUDA."""
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys


def generate():
    import mujoco as mj
    import numpy as np
    if mj.__version__ != "3.3.1":
        raise ValueError("expected MuJoCo 3.3.1")
    rng = np.random.default_rng(9387)
    xml = (Path(__file__).resolve().parents[1]/"examples/core2-servo.xml").read_text()
    tree = """<mujoco><option integrator="implicitfast" timestep=".001" gravity=".7 -.5 -8"/>
    <worldbody><body pos=".1 .2 .7" euler="25 -5 -10">
    <inertial pos=".1 .2 -.1" mass="2" diaginertia=".1 .12 .17" euler="1 4 7"/>
    <joint name="a" type="slide" axis="1 -1 0" ref=".2" damping=".05"/>
    <joint name="b" axis="1 2 3" pos=".03 .01 .1" stiffness=".3" springref="4"/>
    <body pos=".02 .08 .71"><inertial mass=".4" pos=".02 .1 .4" diaginertia=".01 .02 .02"/>
    <joint name="c" axis="0 1 0" damping=".07" armature=".04"/></body>
    <body pos=".1 -.3 .2"><inertial mass=".7" pos=".15 .2 .07" diaginertia=".04 .04 .04"/>
    <joint name="d" axis="1 0 0" damping=".12"/></body></body></worldbody>
    <actuator><motor joint="b" gear="-2" ctrlrange="-.1 .1"/>
    <position joint="c" kp="4" kv=".1" gear="1.5"/><velocity joint="d" kv="2"/>
    </actuator></mujoco>"""
    tendon = """<mujoco><option integrator="implicitfast" timestep=".001"/>
    <worldbody><body><joint name="j1" axis="0 1 1"/>
    <geom type="box" size=".08 .1 .09" pos=".2 .03 0" euler="0 8 20" mass="1.3" contype="0" conaffinity="0"/>
    <body pos=".2 0 .03"><joint type="slide" name="j2" axis="1 1 0"/>
    <geom type="capsule" size=".07 .1" pos=".1 .04 .2" euler="0 90 0" density="530" contype="0" conaffinity="0"/>
    <body pos=".21 0 .1"><joint name="j3" axis="0 1 0" armature=".03"/>
    <geom type="cylinder" size=".1 .15" mass=".53" contype="0" conaffinity="0"/>
    <body pos="0 .2 .1"><joint name="j4" type="slide"/>
    <geom type="ellipsoid" size=".08 .06 .1" mass=".6" contype="0" conaffinity="0"/>
    </body></body></body></body></worldbody>
    <tendon><fixed stiffness="2.7" damping=".23" springlength="-.01 .04">
    <joint joint="j1" coef="1.3"/><joint joint="j2" coef="-.9"/><joint joint="j4" coef=".7"/>
    </fixed></tendon></mujoco>"""
    contacts = """<mujoco><option integrator="implicitfast" timestep=".001" tolerance="1e-14"/>
    <worldbody><geom type="plane" size="1 1 .01" condim="1"/>
    <body pos="0 0 .1"><joint type="slide" damping=".1"/><geom size=".1" condim="1" mass="1"/></body>
    <body pos=".01 0 .302"><joint type="slide"/><geom size=".1" condim="1" mass=".8"/></body>
    </worldbody></mujoco>"""
    limited = tree.replace('name="b"', 'name="b" range="-3 4" margin=".002"')
    for i, method in enumerate(("Euler", "RK4", "implicit", "implicitfast")):
        for src, worlds, steps in [(xml, [1, 33, 65, 513][i], 24), (tree, 7, 64), (tendon, 5, 48), (limited, 4, 48), (contacts, 9, 64)]:
            text = src.replace("implicitfast", method)
            m = mj.MjModel.from_xml_string(text)
            ref = np.empty((steps+1, worlds, 2*m.nv))
            lanes = []
            for w in range(worlds):
                d = mj.MjData(m)
                d.qpos[:] += rng.normal(0, .07, m.nv)
                d.qvel[:] = rng.normal(0, .25, m.nv)
                ref[0, w] = np.r_[d.qpos, d.qvel]
                actions = rng.uniform(-.5, .5, (steps, m.nv+m.nu))
                lanes.append(dict(state=ref[0, w].tolist(), commands=actions.tolist()))
                for t, row in enumerate(actions):
                    d.qfrc_applied[:] = row[:m.nv]
                    d.ctrl[:] = row[m.nv:]
                    mj.mj_step(m, d)
                    ref[t+1, w] = np.r_[d.qpos, d.qvel]
            yield dict(op="rollout", xml=text.replace(' tolerance="1e-14"', ''), lanes=lanes), ref.ravel().tolist()


def verify(exe, cases, backend):
    rows = [dict(req, backend=backend, device=0) for req, _ in cases]
    data = "".join(json.dumps(row)+"\n" for row in rows)
    outputs = subprocess.check_output([exe, "core2"], input=data, text=True, timeout=360).splitlines()
    if len(outputs) != len(rows) or len(rows) != 20:
        raise ValueError("incomplete rollout")
    peak = 0.
    total = 0
    for line, (req, ref) in zip(outputs, cases):
        out = json.loads(line)
        lanes = req["lanes"]
        steps = len(lanes[0]["commands"])
        if (out["engine"], out["backend"], out["shape"]) != (
                "core2", backend, [steps+1, len(lanes), len(lanes[0]["state"])]):
            raise ValueError("unexpected backend or dimensions")
        if (out["device"] == "CPU") != (backend == "cpu"):
            raise ValueError("device mismatch")
        actual = out["trajectory"]
        if len(actual) != len(ref) or not all(map(math.isfinite, actual)):
            raise ValueError("invalid trajectory")
        err = max(abs(x-y) for x, y in zip(actual, ref))
        if err > 1e-8:
            raise ValueError((backend, len(lanes), err))
        peak = max(peak, err)
        total += len(lanes)*steps
    print(backend, out["device"], total, "world-steps, max error", peak, flush=True)


if __name__ == "__main__":
    if "--export" in sys.argv:
        cases = list(generate())
        with gzip.open(sys.argv[2], "wt") as f:
            json.dump(cases, f, separators=(",", ":"), allow_nan=False)
    else:
        with gzip.open(sys.argv[2], "rt") as f:
            cases = json.load(f)
    verify(sys.argv[1], cases, "cpu")
    if "--cuda" in sys.argv:
        verify(sys.argv[1], cases, "cuda")
