"""Exercise the native-only installed Studio, worker and replay."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.modules["mujoco"] = None
from embuddies import _native
from embuddies.desk import Desk

if _native.HAS_MUJOCO:
    raise SystemExit("install a native-only wheel to run this check")
suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),
                                            "test_native_studio.py")
if not suite.countTestCases() or not unittest.TextTestRunner().run(suite).wasSuccessful():
    raise SystemExit(1)
with tempfile.TemporaryDirectory() as tmp:
    desk = Desk(tmp)
    try:
        desk.train("bc",1,"contacts",8)
        proc,folder,key = desk.worker
        if proc.wait(timeout=180) != 0:
            raise RuntimeError((folder/"log").read_text()[-1000:])
        report = desk.job()["report"]
        assert report["physics"] == "emb-dynamics" and report["contacts"]
        desk.simulate(True)
        assert desk.play["frames"][-1]["tick"] == 480
        print("NATIVE_STUDIO_OK",report["device"],report["steps"],key)
    finally:
        desk.close()
