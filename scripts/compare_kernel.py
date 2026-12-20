"""Matched SI models. MuJoCo is required only by this offline comparison."""
import argparse
import json
import math
import pathlib
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

X, Y, Z = np.eye(3).tolist()


def xyz(x):
    return ' '.join(map(str, x))


def axis(a, slide=False):
    return dict(type="slide" if slide else "hinge", axis=a, range=[-2., 2.],
                armature=.02, kp=5., damping=.4)


def link(name, pos, axes, parent=None, offset=(0, 0, 0)):
    j = axes[0] if len(axes) == 1 else dict(type="compound", axes=axes)
    b = dict(id=name, pos=pos, joint=j,
             parts=[dict(id="solid", kind="box", size=[.06, .04, .08],
                         pos=offset, density=1000, friction=.6)])
    if parent:
        b["parent"] = parent
    return b


def cases():
    for name, axes in [("universal", [axis(X), axis(Y)]),
                       ("cartesian", [axis(X, True), axis(Y, True), axis(Z, True)]),
                       ("mixed", [axis(Z), axis(X, True), axis(Y)])]:
        yield name, dict(bodies=[link("arm", [0, 0, 1], axes, offset=[.09, .03, -.06])]), 200, 10
    for length in [.25, .4, .6]:
        bodies = [link("left", [0, 0, 1], [axis(Z)]),
                  link("bar", [0, length, 0], [axis(Z)], "left"),
                  link("right", [.5, 0, 1], [axis(Z)])]
        pins = [dict(a="bar", b="right", local_a=[.5, 0, 0], local_b=[0, length, 0])]
        yield "fourbar_"+str(length), dict(bodies=bodies, pins=pins), 300, 10
    # Unequal rocker lengths exercise nonlinear closure over the same duration.
    for dt in (.0005, .001, .002):
        bodies = [link("left", [0, 0, 1], [axis(Z)]),
                  link("bar", [0, .3, 0], [axis(Z)], "left"),
                  link("right", [.5, 0, 1], [axis(Z)])]
        pins = [dict(a="bar", b="right", local_a=[.5, .1, 0], local_b=[0, .4, 0])]
        yield "fourbar_asym_"+str(dt), dict(bodies=bodies, pins=pins, dt=dt), 300, round(.01/dt)
    for label in ("wall", "limit", "both"):
        a, b = axis(X, True), axis(X, True)
        if label != "wall":
            b["range"] = [-.08, .08]
        bodies = [link("motor", [0, 0, 1], [a]), link("follower", [0, .2, 1], [b])]
        if label != "limit":
            bodies.append(dict(id="stop", pos=[.14, 0, 1],
                               parts=[dict(id="solid", kind="box", size=[.06]*3, friction=.6)]))
        yield "coupled_"+label, dict(bodies=bodies, pins=[
            dict(a="motor", b="follower", local_a=[0, .2, 0], local_b=[0]*3)]), 200, 10
    for mu in [.1, .4, .8]:
        floor = dict(id="floor", pos=[0, 0, -.05],
                     parts=[dict(kind="box", id="surface", size=[5, 5, .1], friction=mu)])
        box = dict(id="block", joint=dict(type="free"), pos=[0, 0, .03], velocity=[.7, 0, 0],
                   parts=[dict(id="solid", kind="box", size=[.12, .12, .06], friction=.05, density=700)])
        yield "slide_"+str(mu), dict(bodies=[floor, box], friction_mix="max"), 100, 10
    pendulum = link("pendulum", [0, 0, 1], [axis(Y)], offset=[.17, 0, -.25])
    pendulum["joint"].update(kp=0., damping=0.)
    yield "pendulum", dict(bodies=[pendulum]), 500, 200


def reference(scene):
    root = ET.Element("mujoco")
    add = ET.SubElement
    add(root, "compiler", angle="radian")
    add(root, "option", timestep=str(scene["dt"]), integrator="Euler")
    world = add(root, "worldbody")
    act = add(root, "actuator")
    bodies = {}
    for b in scene["bodies"]:
        el = add(bodies[b["parent"]] if "parent" in b else world,
                 "body", name=b["id"], pos=xyz(b["pos"]))
        bodies[b["id"]] = el
        j = b.get("joint")
        if j and j["type"] == "free":
            add(el, "freejoint")
        elif j:
            for i, a in enumerate(j.get("axes", [j])):
                key = b["id"]+str(i)
                add(el, "joint", name=key, type=a["type"], axis=xyz(a["axis"]),
                    range=xyz(a["range"]), damping=str(a["damping"]), armature=str(a["armature"]))
                add(act, "position", joint=key, kp=str(a["kp"]))
        for p in b["parts"]:
            add(el, "geom", type="box", size=xyz(np.array(p["size"])/2),
                pos=xyz(p.get("pos", [0]*3)), density=str(p.get("density", 600)),
                friction=str(p["friction"]))
    if scene.get("pins"):
        eq = add(root, "equality")
        for p in scene["pins"]:
            add(eq, "connect", body1=p["a"], body2=p["b"], anchor=xyz(p["local_a"]))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(model)
    if "velocity" in scene["bodies"][-1]:
        data.qvel[:3] = scene["bodies"][-1]["velocity"]
    return model, data


def trial(binary, folder, name, scene, frames, stride, gpu):
    model, data = reference(scene)
    u = [[.25*math.sin(.08*t+.6*i) for i in range(model.nu)] for t in range(frames)]
    if name.startswith("coupled"):
        u = [[.4 if t < frames//2 else -.4, 0.] for t in range(frames)]
    path, commands = folder/"scene.json", folder/"actions.json"
    path.write_text(json.dumps(scene))
    commands.write_text(json.dumps(u))

    def run(device):
        args = [binary, "batch", path, commands, "--worlds", "2", "--stride", str(stride)]
        if device:
            args.extend(["--cuda-physics", "0"])
        lines = subprocess.check_output(args, timeout=180).splitlines()
        assert len(lines) == frames+2
        rows = [json.loads(line)["states"] for line in lines[2:]]
        assert all(a == b for a, b in rows)
        return np.array([a["qpos"] + a["qvel"] for a, _ in rows])

    host = run(False)
    gpu_error = float(np.max(abs(run(True)-host))) if gpu else None
    ref = []
    for action in u:
        data.ctrl[:] = action
        mj.mj_step(model, data, nstep=stride)
        ref.append(np.r_[data.qpos, data.qvel])
    ref = np.array(ref)
    err = abs(host-ref)
    assert np.isfinite(err).all()
    row = dict(steps=frames*stride, stride=stride, dt=scene["dt"],
               peak_q=float(err[:, :model.nq].max()), peak_v=float(err[:, model.nq:].max()),
               cuda_cpu_max=gpu_error)
    if name.startswith("fourbar"):
        def gap(x):
            a, b, c = x[:, :3].T
            s = scene["pins"][0]["local_b"][1]
            r = scene["bodies"][1]["pos"][1]
            return float(np.max(np.hypot(s*np.sin(c)-r*np.sin(a)+.5*(np.cos(a+b)-1)-(s-r)*np.sin(a+b),
                                         r*np.cos(a)-s*np.cos(c)+.5*np.sin(a+b)+(s-r)*np.cos(a+b))))
        row.update(pin_m=gap(host), reference_pin_m=gap(ref))
    if name.startswith("coupled"):
        row.update(closure_m=float(np.max(abs(host[:, 0]-host[:, 1]))),
                   reference_closure_m=float(np.max(abs(ref[:, 0]-ref[:, 1]))),
                   excursion_m=[float(host[:, 0].min()), float(host[:, 0].max())])
    if name.startswith("slide"):
        row.update(peak_linear_mps=float(err[:, 7:10].max()),
                   peak_angular_radps=float(err[:, 10:].max()))
        row.update(travel_m=float(host[-1, 0]), reference_m=float(ref[-1, 0]),
                   peak_center_m=float(err[:, :3].max()))
    if name == "pendulum":
        def drift(x):
            v = np.empty(1)
            mj.mj_resetData(model, data)
            mj.mj_forward(model, data)
            mj.mj_mulM(model, data, v, np.ones(1))
            q = x[:, 0]
            h = -.17*np.sin(q)-.25*np.cos(q)
            e = model.body_mass[1]*9.81*(h+.25)+.5*v[0]*x[:, 1]**2
            return float(np.max(abs(e)))
        row.update(energy_J=drift(host), reference_energy_J=drift(ref))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--cuda", action="store_true")
    a = parser.parse_args()
    assert mj.__version__ == "3.3.1"
    report = dict(mujoco=mj.__version__, trials={})
    with tempfile.TemporaryDirectory() as root:
        for name, scene, frames, stride in cases():
            scene.setdefault("dt", .001)
            row = trial(a.binary.resolve(), pathlib.Path(root), name, scene, frames, stride, a.cuda)
            report["trials"][name] = row
            print(name, row, flush=True)
            a.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    for name, r in report["trials"].items():
        if a.cuda:
            assert r["cuda_cpu_max"] < 1e-6, name
        if name in ("universal", "mixed", "cartesian"):
            assert r["peak_q"] < 1e-8 and r["peak_v"] < 1e-8, name
        if "pin_m" in r:
            assert r["pin_m"] < 1e-5 and r["peak_q"] < .05, name
        if "closure_m" in r:
            assert r["closure_m"] < 1e-6 and r["excursion_m"][1] > .07, name
        if "travel_m" in r:
            assert r["peak_center_m"] < .02, name
        if "energy_J" in r:
            assert r["energy_J"] < .002 and r["peak_q"] < 1e-6, name


if __name__ == "__main__":
    main()
