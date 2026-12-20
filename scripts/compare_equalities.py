"""Compare generalized constraints and SI loads with stock MuJoCo 3.3.1.

All models use the same solver settings. The reference uses compliant
equalities, the native solver enforces bilateral velocity constraints.
"""
import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np


def part(pos=(0, 0, 0)):
    return dict(id="solid", kind="box", size=[.06, .08, .1], pos=pos, density=500, friction=.5)


def body(key, pos, joint, offset=(0, 0, 0)):
    return dict(id=key, pos=pos, joint=joint, parts=[part(offset)])


def drive():
    return dict(type="hinge", axis=[0, 0, 1], range=[-2, 2], kp=3, damping=.2, armature=.015)


def text(seq):
    return " ".join(map(str, seq))


def corpus():
    for label, spin, offset in [
        ("spherical", [0, 0, 0], [.12, 0., -.16]),
        ("oblique", [1, -.5, 2], [.06, .1, -.17]),
        ("spin", [2, -3, 4], [0., 0., 0.]),
    ]:
        bob = body("bob", [0, 0, 1], dict(type="ball"), offset)
        bob.update(omega=spin, velocity=np.cross(spin, offset).tolist())
        xml = f'<body pos="0 0 1"><joint type="ball"/><geom type="box" size=".03 .04 .05" pos="{text(offset)}"/></body>'
        yield label, dict(bodies=[bob]), xml, "", 0, 2000
    for poly in [[0, 1, 0, 0, 0], [0, -.6, .4, .2, -.5], [0, 1.5, -.2, 0, .08]]:
        bodies = [body(name, [i*.4, 0, 1], drive()) for i, name in enumerate(("shaft", "cam"))]
        xml = ''.join(f'<body pos="{text(b["pos"])}"><joint name="{b["id"]}" axis="0 0 1" armature=".015" damping=".2"/><geom type="box" size=".03 .04 .05"/></body>' for b in bodies)
        eq = dict(type="joint", a="cam", b="shaft", polycoef=poly)
        ref = f'<equality><joint joint1="cam" joint2="shaft" polycoef="{text(poly)}"/></equality>'
        yield "cam_"+str(poly[1]), dict(bodies=bodies, equalities=[eq]), xml, ref, 2, 1200
    for count in [1, 2, 3]:
        bodies = [body("shaft", [0, 0, 1], drive())]
        xml = '<body name="shaft" pos="0 0 1"><joint name="shaft" axis="0 0 1" armature=".015" damping=".2"/><geom type="box" size=".03 .04 .05"/></body>'
        constraints, eq = [], "<equality>"
        prev = "shaft"
        angle = 0
        for i in range(1, count+1):
            key = "segment"+str(i)
            anchor = [.18*math.cos(angle), -.18*math.sin(angle), 0]
            angle = .25*i
            b = body(key, [.18*i, 0, 1], dict(type="free"))
            b["quat"] = [math.cos(angle/2), 0, 0, math.sin(angle/2)]
            bodies.append(b)
            xml += f'<body name="{key}" pos="{text(b["pos"])}" quat="{text(b["quat"])}"><freejoint/><geom type="box" size=".03 .04 .05"/></body>'
            constraints.append(dict(type="weld", a=prev, b=key, local_a=anchor))
            eq += f'<weld body1="{prev}" body2="{key}"/>'
            prev = key
        yield "weld_"+str(count), dict(bodies=bodies, equalities=constraints), xml, eq+"</equality>", 1, 1000
    for shape in ["box", "sphere"]:
        for density in [300, 1200]:
            for height in [.05, .15]:
                floor = body("table", [0, 0, -.05], dict(type="fixed"))
                floor["parts"][0]["size"] = [2, 2, .1]
                obj = body("load", [0, 0, height], dict(type="free"))
                size = ".03 .04 .05"
                if shape == "sphere":
                    obj["parts"] = [dict(id="solid", kind="sphere", radius=.05, friction=.5)]
                    size = ".05"
                obj["parts"][0]["density"] = density
                scene = dict(bodies=[floor, obj], contact_response=dict(time_constant=.02, damping_ratio=1, cone="pyramid"))
                xml = f'<geom type="box" size="1 1 .05" pos="0 0 -.05"/><body pos="0 0 {height}"><freejoint/><geom type="{shape}" size="{size}" density="{density}"/></body>'
                yield f"load_{shape}_{density}_{height}", scene, xml, "", 0, 600


def compare(binary, root, name, scene, xml, eq, n, steps, cuda):
    scene["dt"] = .001
    source, actions = root/"input.json", root/"actions.json"
    source.write_text(json.dumps(scene))
    u = [[.25*math.sin(.006*i+.9*j) for j in range(n)] for i in range(steps)]
    actions.write_text(json.dumps(u))
    model = mj.MjModel.from_xml_string(f'<mujoco><option timestep=".001"/><default><geom density="500" friction=".5"/></default><worldbody>{xml}</worldbody>{eq}</mujoco>')
    data = mj.MjData(model)
    if scene["bodies"][0]["joint"]["type"] == "ball":
        data.qvel[:] = scene["bodies"][0]["omega"]
    out = subprocess.check_output([binary, "simulate", source, actions, "--stride", "1"], timeout=90)
    host = [json.loads(row) for row in out.splitlines()[1:]]
    assert len(host) == steps
    q = np.array([row["qpos"] for row in host])
    v = np.array([row["qvel"] for row in host])
    residuals = np.array([row["equality_residuals"] for row in host])
    report = dict(steps=steps)
    assert np.isfinite(q).all() and np.isfinite(v).all()
    if cuda:
        actions.write_text(json.dumps(u[::10]) if not n else json.dumps(u))
        batch = subprocess.check_output([binary, "batch", source, actions, "--worlds", "2", "--stride", "1" if n else "10", "--cuda-physics", "0"], timeout=120)
        lanes = [json.loads(x)["states"] for x in batch.splitlines()[2:]]
        assert all(a == b for a,b in lanes)
        stride = 1 if n else 10
        dev = np.array([a["qpos"]+a["qvel"] for a,_ in lanes])
        report["cuda_max"] = float(abs(dev-np.c_[q,v][stride-1::stride]).max())
    ref, forces = [], []
    for action in u:
        if n:
            data.qfrc_applied[:n] = 3*(action-data.qpos[:n])
        mj.mj_step(model, data)
        ref.append(data.qpos.copy())
        total = 0
        for j in range(data.ncon):
            wrench = np.empty(6)
            mj.mj_contactForce(model, data, j, wrench)
            total += wrench[0]
        forces.append(total)
    ref = np.array(ref)
    if scene.get("rotation_integrator") == "euler":
        report.update(peak_coordinate=float(abs(q-ref).max()))
        if name.startswith("load"):
            force = np.array([r["normal_load_N"][-1] for r in host])
            baseline = np.array(forces)
            report.update(steady_error_N=float(abs(force[-100:].mean()-baseline[-100:].mean())),
                          peak_force_error_N=float(abs(force-baseline).max()))
        if name.startswith(("weld", "connect")):
            report.update(reference_tip_m=float(np.linalg.norm(q[:, -7:-4]-ref[:, -7:-4], axis=1).max()))
        return report
    if name.startswith("load"):
        force = np.array([r["normal_load_N"][-1] for r in host])
        baseline = np.array(forces)
        weight = model.body_mass[-1]*9.81
        report.update(weight_N=weight, steady_N=float(force[-100:].mean()), reference_N=float(baseline[-100:].mean()),
                      peak_N=float(force.max()), reference_peak_N=float(baseline.max()),
                      total_Ns=float(force.sum()*.001), reference_Ns=float(baseline.sum()*.001),
                      force_mae_N=float(abs(force-baseline).mean()))
    elif name.startswith("cam"):
        report.update(closure_rad=float(abs(residuals).max()), peak_rad=float(abs(q-ref).max()))
    elif name.startswith("weld"):
        # Independent rigid-limit check: same geometry and inertia on a single
        # shaft. Default MuJoCo welds have finite stiffness under gravity.
        import xml.etree.ElementTree as ET
        root_xml = ET.fromstring(f"<root>{xml}</root>")
        shaft = root_xml[0]
        for link in root_xml[1:]:
            link.remove(link.find("freejoint"))
            link.set("pos", text([float(link.get("pos").split()[0]), 0, 0]))
            shaft.append(link)
        rigid = mj.MjModel.from_xml_string(f'<mujoco><option timestep=".001"/><default><geom density="500" friction=".5"/></default><worldbody>{ET.tostring(shaft, encoding="unicode")}</worldbody></mujoco>')
        state = mj.MjData(rigid)
        tip = []
        for action in u:
            state.qfrc_applied[0] = 3*(action[0]-state.qpos[0])
            mj.mj_step(rigid, state)
            mj.mj_kinematics(rigid, state)
            tip.append(state.xpos[-1].copy())
        report["rigid_tip_m"] = float(np.linalg.norm(q[:, -7:-4]-tip, axis=1).max())
        report.update(anchor_m=float(np.linalg.norm(residuals[:, ::2], axis=2).max()),
                      orientation_rad=float(2*np.arcsin(np.linalg.norm(residuals[:, 1::2], axis=2).max())),
                      reference_tip_m=float(np.linalg.norm(q[:, -7:-4]-ref[:, -7:-4], axis=1).max()))
    else:
        norms = np.linalg.norm(q[:, 3:], axis=1)
        cos = abs((q[:, 3:]*ref).sum(axis=1)/norms)
        report.update(norm_error=float(abs(norms-1).max()), anchor_m=float(np.linalg.norm(q[:, :3]-[0,0,1],axis=1).max()),
                      peak_rad=float(2*np.arccos(np.clip(cos, 0, 1)).max()))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cuda",action="store_true")
    args=parser.parse_args()
    assert mj.__version__=="3.3.1"
    results={}
    with tempfile.TemporaryDirectory() as folder:
        for name,*case in corpus():
            r=compare(args.binary.resolve(), Path(folder), name,*case,args.cuda)
            print(name,r,flush=True)
            results[name]=r
            args.output.write_text(json.dumps(results,indent=2,allow_nan=False))
    for name,r in results.items():
        if args.cuda:
            assert r["cuda_max"]<1e-5,name
        if "weight_N" in r:
            assert abs(r["steady_N"]/r["weight_N"]-1)<.01,name
            assert abs(r["total_Ns"]/r["reference_Ns"]-1)<.02,name
            assert abs(r["peak_N"]/r["reference_peak_N"]-1)<.1,name
        if "peak_rad" in r:
            assert r["peak_rad"]<.01,name
        if "norm_error" in r:
            assert r["norm_error"]<1e-12 and r["anchor_m"]<1e-4,name
        if "orientation_rad" in r:
            assert r["rigid_tip_m"] < 1e-4,name
            assert r["orientation_rad"]<1e-4 and r["anchor_m"]<1e-4,name
        if "closure_rad" in r:
            assert r["closure_rad"]<1e-5,name


if __name__=="__main__":
    main()
