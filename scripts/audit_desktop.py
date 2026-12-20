"""Exercise Studio from a directory with just the native executable."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
from audit_studio_cli import call, EX


@contextmanager
def desktop(exe):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / exe.name
        shutil.copy2(exe, path)
        p = sp.Popen([path, "desktop", "--port", "0"], cwd=folder,
                     env=dict(os.environ, PATH=""), stdout=sp.PIPE, text=True)
        try:
            url = p.stdout.readline().strip()
            assert url.startswith("http://127.0.0.1:")
            yield url
        finally:
            p.terminate()
            p.wait(timeout=10)


def robot_import(url, state):
    """The importer must only use explicitly attached files."""
    import struct
    import urllib.request
    import urllib.error
    from audit_studio_cli import client

    xml = (EX / "inspection-visual.urdf").read_bytes()
    obj = b"v 0 0 0\nv 0.01 0 0\nv 0 0.01 0\nf 1 2 3\n"
    stl = bytes(80) + struct.pack("<I12fH", 1, 0, 0, 1, 0, 0, 0, .01, 0, 0, 0, .01, 0, 0)
    template = b'<box size="0.08 0.012 0.012"/>'
    assert template in xml

    def upload(files, bad=False, extra=b""):
        header = dict(rev=state["rev"], files=[dict(name=k, size=len(b)) for k, b in files])
        body = json.dumps(header).encode() + b"\n" + b"".join(b for _, b in files) + extra
        req = urllib.request.Request(url + "robot", body, {"X-Emb-Studio": "1",
                                                          "Content-Type": "application/octet-stream"})
        try:
            with client.open(req, timeout=15) as response:
                result = json.load(response)
            assert not bad
            return result
        except urllib.error.HTTPError as exc:
            if not bad or exc.code != 400:
                raise AssertionError(exc.read()) from exc
            assert call(url, "state") == state

    for name, data in (("tip.obj", obj), ("tip.stl", stl)):
        ref = ('<mesh filename="meshes/' + name + '"/>').encode()
        doc = xml.replace(template, ref, 1)
        upload([("test.urdf", doc)], bad=True)
        upload([("test.urdf", doc), (name, data), (name, data)], bad=True)
        upload([("test.urdf", doc.replace(b"meshes/", b"../")), (name, data)], bad=True)
        upload([("test.urdf", doc), (name, data)], bad=True, extra=b"trailing")
        state = upload([(name, data), ("test.urdf", doc)])
        scene = state["scene"]
        assert scene["name"] == "inspection_stage"
        assert any(p["kind"] == "surface" and p["faces"]
                   for b in scene["bodies"] for p in b.get("visuals", []))
        view = call(url, "fit", rev=state["rev"])
        assert len(view["focus"]) == 3 and 0 < view["distance"] < 3
        call(url, "fit", rev=state["rev"], body="__missing__", bad=True)
        assert call(url, "frame", True, rev=state["rev"], draft=True,
                    focus=view["focus"], cam=[70,-20,view["distance"],1.6])
        target = dict(op="goal", value=[.4, .05])
        state = call(url, "edit", rev=state["rev"], ops=[target])
        state = call(url, "seek", rev=state["rev"], to=32)
        assert state["row"]["tick"] == 320
        state = call(url, "state")
    upload([("invalid.xml", b'<mujoco><include file="../bad.xml"/></mujoco>')], bad=True)
    state = upload([("gantry.xml", (EX/"gantry.xml").read_bytes())])
    assert state["scene"]["mjcf"]["joints"]["swing"] == "arm"
    op = dict(op="part", body="rail", part="carriage", value=dict(rgba=[1., 0., 0., 1.]))
    state = call(url, "edit", rev=state["rev"], ops=[op])
    state = call(url, "seek", rev=state["rev"], to=5)
    assert state["row"]["tick"] > 0
    state = upload([("instrumented.xml", (EX/"instrumented.xml").read_bytes())])
    initial = state["row"]["sensors"]
    assert len(initial) == 18 and initial["time"] == [0.]
    state = call(url, "seek", rev=state["rev"], to=5)
    assert state["row"]["sensors"]["time"][0] > 0
    state = call(url, "seek", rev=state["rev"], to=0)
    assert state["row"]["sensors"] == initial
    state = upload([("tendons.xml", (EX/"tendons.xml").read_bytes())])
    assert abs(state["row"]["sensors"]["length"][0]-.9085598746146148) < 1e-10
    view = dict(rev=state["rev"], cam=[84,-14,1.,1.5], focus=[0,0,.48], draft=True, flat=True)
    assert call(url, "frame", True, **view) != call(url, "frame", True, collision=True, **view)
    patch = dict(op="tendon", name="cable", value=dict(damping=1.25, stiffness=12.))
    state = call(url, "edit", rev=state["rev"], ops=[patch])
    assert state["scene"]["tendons"][1]["damping"] == 1.25
    state = call(url, "undo", rev=state["rev"])
    assert state["scene"]["tendons"][1]["damping"] == .35
    print("MJCF and URDF import, editing, simulation, path rejection and rollback OK")


def verify(binary):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = root / binary.name
        shutil.copy2(binary, exe)
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "TEMP", "TMP") if k in os.environ}
        env.update(PATH="", PYTHONPATH="", EMB_PYTHON=str(root / "absent"))
        opts = dict(cwd=root, env=env, stdout=sp.PIPE, text=True)
        assert "native Rust" in sp.check_output([exe, "--version"], cwd=root, env=env, text=True)
        assert sp.run([exe, "not-a-command"], stderr=sp.PIPE, **opts).returncode == 2
        p = sp.Popen([exe, "desktop"], **opts)
        try:
            url = p.stdout.readline().strip()
            assert url.startswith("http://127.0.0.1:")
            state = call(url, "state")
            assert state["driver"] == "servo" and state["physics"] == "cpu"
            assert len(state["joints"]) == 2 and state["length"] == 32
            for kind in ("stage", "hinge", "transfer", "linear"):
                state = call(url, "load", rev=state["rev"], builtin=kind)
                before = state["row"]
                end = call(url, "seek", rev=state["rev"], to=32)
                assert end["row"]["tick"] == 320 and before["qpos"] != end["row"]["qpos"]
                assert call(url, "seek", rev=end["rev"], to=0)["row"] == before
                state = call(url, "state")
            scene = json.loads((EX / "transfer.json").read_bytes())
            state = call(url, "load", rev=state["rev"], scene=scene)
            assert state["scene"] == scene
            assert call(url, "load", bad=True, rev=state["rev"], scene={"bodies": []})
            assert call(url, "state") == state
            prev = call(url, "undo", rev=state["rev"])
            assert prev["joints"] == ["linear"]
            assert call(url, "redo", rev=prev["rev"])["scene"] == scene
            robot_import(url, call(url, "state"))
            assert list(root.iterdir()) == [exe]
            print("Standalone Studio: no setup files, four simulations, import, undo and redo OK")
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    verify(parser.parse_args().binary.resolve(strict=True))
