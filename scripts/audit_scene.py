"""Audit the standalone Rust CLI against the original Python scene assembler."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from embuddies import _native
from embuddies.contact import compile_contact, compile_physics


def check(exe, scene, commands, stride, tmp):
    source, actions = tmp / "scene.json", tmp / "actions.json"
    source.write_text(json.dumps(scene, allow_nan=False), encoding="utf8")
    actions.write_text(json.dumps(commands, allow_nan=False), encoding="utf8")
    env = dict(os.environ, EMB_PYTHON=str(tmp/"no-such-interpreter"), PYTHONPATH="")
    proc = subprocess.run([exe, "simulate", source, actions, "--stride", str(stride)],
                          env=env, check=True, capture_output=True)
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(rows) == len(commands)+1
    names, labels, spec = compile_contact(scene)
    template = compile_physics(scene)
    assert names == template.joints == rows[0]["joints"]
    assert labels == template.labels == list(map(tuple, rows[0]["parts"]))
    assert template.colliders == len(spec[2])
    old = _native.Dynamics(*spec)
    new = template.dynamics()
    peak = 0.
    for i, row in enumerate(rows):
        if i == 0:
            x, y = old.observe(), new.observe()
            assert old.initial_penetration() == row["initial_penetration"]
        else:
            u = commands[i-1]
            x, contacts = old.control_interval(u, stride, 0, 2**64-1)
            y, actual = new.control_interval(u, stride, 0, 2**64-1)
            assert contacts == actual
            assert row["ncon"] == len(old.contacts())
            assert row["part_steps"] == [c[2] for c in contacts]
            assert row["part_first"] == [-1 if c[1] is None else c[1] for c in contacts]
            np.testing.assert_array_equal(row["part_impulse"], [c[0] for c in contacts])
        assert x == y
        assert x[0] == row["tick"] and x[2] == row["time"]
        for k, a in (("qpos", x[3]), ("qvel", x[4])):
            peak = max(peak, max((abs(p-q) for p,q in zip(row[k],a)), default=0.))
            np.testing.assert_array_equal(row[k], a)
    print("SCENE_OK", len(names), len(labels), template.colliders, x[0], peak)
    return rows


def check_sensors(exe, scene, tmp):
    from embuddies import World
    src, cmds, frames = tmp/"linear.json", tmp/"controls.json", tmp/"frames"
    src.write_text(json.dumps(scene), encoding="utf8")
    actions = [[.27]]*10+[[.02]]*10
    cmds.write_text(json.dumps(actions), encoding="utf8")
    args = [exe, "simulate", src, cmds, "--frames", frames, "--stride", "10"]
    env = dict(os.environ, EMB_PYTHON=str(tmp/"absent"), PYTHONPATH="")
    proc = subprocess.run(args, env=env, capture_output=True, check=True)
    assert (frames/"states.jsonl").read_bytes() == proc.stdout
    assert subprocess.run(args, env=env, capture_output=True).returncode != 0
    meta = json.loads((frames/"camera.json").read_bytes())
    assert (meta["width"],meta["height"],meta["frames"]) == (160,120,21)
    w = World.load(scene)
    try:
        fields = {"rgb":"rgb.u8","part_id":"part.u16","depth":"depth.f32","normal":"normal.f32"}
        data = {k:(frames/path).read_bytes() for k,path in fields.items()}
        for i in range(len(actions)+1):
            if i:
                w.control_interval(actions[i-1],10)
            ref = w.render(160,120)
            assert ref["tick"] == i*10
            for k in fields:
                expected = ref[k].tobytes()
                n = len(expected)
                assert len(data[k]) == n*meta["frames"]
                assert data[k][n*i:n*(i+1)] == expected, (i,k)
        print("SENSOR_OK", meta["frames"], list(fields))
    finally:
        w.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("--panda", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        exe = args.exe.resolve(strict=True)
        linear = json.loads((root/"examples/linear.json").read_bytes())
        check_sensors(exe, linear, t)
        check(exe, linear, [[.27]]*25+[[.02]]*25, 10, t)
        linear.update(contact_response=dict(time_constant=.02, damping_ratio=1, cone="pyramid"))
        check(exe, linear, [[.22]]*30, 10, t)
        import runpy
        mixed = runpy.run_path(str(root/"examples/demo.py"))["demo"]()
        check(exe, mixed, [[.1,.8]]*50, 10, t)
        solid = dict(kind="difference", id="frame",
                     operands=[dict(kind="box", size=[.24,.24,.06]),
                               dict(kind="cylinder", radius=.05, height=.14, sectors=8)])
        payload = dict(kind="sphere", id="ball", radius=.025)
        shape = dict(bodies=[dict(id="base", parts=[solid]),
                             dict(id="cap", parts=[payload], pos=[0,0,.15], joint=dict(type="free"))])
        check(exe, shape, [[]]*25, 5, t)
        shape["collision_proxies"] = dict(frame="convex_hull")
        check(exe, shape, [[]]*25, 5, t)
        if args.panda:
            from embuddies.arm_demo import bench, lift
            scene = bench(args.panda)
            ref = lift(scene)
            assert ref["success"]
            rows = check(exe, scene, [f["action"] for f in ref["frames"][1:]], 10, t)
            np.testing.assert_array_equal([r["qpos"] for r in rows], [f["q"] for f in ref["frames"]])
            z = len(rows[0]["joints"])+2
            print("PANDA_LIFT_M", rows[-1]["qpos"][z]-rows[0]["qpos"][z])
