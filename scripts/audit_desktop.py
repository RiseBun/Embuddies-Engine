"""Exercise Studio from a directory with just the native executable."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
from audit_studio_cli import call, EX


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
