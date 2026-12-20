"""Standalone Engine boundaries and coupled edits, including local mass properties."""
from audit_desktop import desktop
from audit_studio_cli import call, client
from pathlib import Path
import subprocess
import math
import sys


def check(exe):
    raw = exe.read_bytes()
    for key in (b".entry actor_step(", b".entry ppo_step(", b".entry ppo_bridge(",
                b"emb.studio.ppo.v1", b"EMBRSD01", b"EMBPPO01"):
        assert key not in raw, key
    help_text = subprocess.check_output([exe, "--help"])
    for command in ("ppo", "assess", "rollout", "episodes", "imitate"):
        assert command.encode() not in help_text
        assert subprocess.run([exe, command, "--help"], capture_output=True).returncode != 0
    with desktop(exe) as u:
        for path in ("", "studio.js", "studio.css"):
            with client.open(u+path, timeout=5) as f:
                source = f.read()
            assert all(key not in source for key in (b'id="lab"', b"updateLab(", b"#lab ", b" PPO"))
        state = call(u, "state")
        for op in ["lab", "train", "checkpoint", "control", "cancel"]:
            assert "unknown operation" in call(u, op, bad=True, rev=state["rev"])
        part = dict(kind="box", size=[.08, .04, .06], pos=[.01, 0, .005])
        obj = dict(id="payload", pos=[0, 0, .025], joint=dict(type="free"),
                   parts=[dict(part, id="solid", density=500)],
                   visuals=[dict(part, id="skin", rgba=[.4,.5,.6,1], replaces=["solid"], scale=[1, 1, 1])])
        floor = dict(id="floor", pos=[0, 0, -.02],
                     parts=[dict(kind="box", id="slab", size=[1, 1, .04])])
        doc = dict(dt=.001, bodies=[floor, obj])
        state = call(u, "load", rev=state["rev"], scene=doc)
        def inspect(s):
            return call(u, "inspect", rev=s["rev"], body="payload")
        def fit(s):
            return call(u, "fit", rev=s["rev"], body="payload")
        a, f = inspect(state), fit(state)
        op = dict(op="scale_body", body="payload", factor=2, keep_bottom=True)
        for invalid in [dict(op, factor=0), dict(op, factor=-1), dict(op, keep_bottom=False)]:
            call(u, "edit", rev=state["rev"], ops=[invalid], bad=True)
            assert call(u, "state") == state
        new = call(u, "edit", rev=state["rev"], ops=[op])
        b, g = inspect(new), fit(new)
        assert math.isclose(b["mass"], 8*a["mass"])
        assert math.isclose(g["distance"], 2*f["distance"])
        for i in range(3):
            assert math.isclose(b["com"][i], 2*a["com"][i], abs_tol=1e-12)
            for j in range(3):
                assert math.isclose(b["inertia"][i][j], 32*a["inertia"][i][j], abs_tol=1e-12)
        body = new["scene"]["bodies"][1]
        assert body["parts"][0]["pos"] == body["visuals"][0]["pos"] == [.02, 0, .01]
        assert body["visuals"][0]["scale"] == [2, 2, 2]
        assert math.isclose(body["pos"][2], .05)
        old = call(u, "undo", rev=new["rev"])
        assert old["scene"] == doc and inspect(old) == a
        again = call(u, "redo", rev=old["rev"])
        assert again["scene"] == new["scene"] and inspect(again) == b
        print("Pure engine, no training endpoints. Mass kg", a["mass"], b["mass"],
              "COM", b["com"], "inertia ratio 32, floor, rollback and undo passed")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(strict=True))
