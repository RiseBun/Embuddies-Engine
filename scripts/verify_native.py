"""Run from outside the source tree against the installed native-only wheel."""
from pathlib import Path
import sys
import unittest
import tempfile
import importlib.metadata as md

sys.modules["mujoco"] = None
from embuddies import _native
from embuddies.learn import run

assert not _native.HAS_MUJOCO and not hasattr(_native,"Native")
assert not any(r.lower().startswith("mujoco") and ";" not in r
               for r in md.requires("embuddies-engine"))
print("Native-only extension",_native.__file__)
suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),
                                             "test_native_world.py")
suite.addTests(unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),
                                                "test_native_geometry.py"))
suite.addTests(unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),
                                                "test_native_compound.py"))
suite.addTests(unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),
                                                "test_native_drives.py"))
suite.addTests(unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),
                                                "test_native_cuda.py"))
for pattern in ("test_wrenches.py", "test_tactile.py", "test_native_family.py", "test_native_edits.py", "test_native_urdf.py", "test_free_surfaces.py"):
    suite.addTests(unittest.defaultTestLoader.discover(
        str(Path(__file__).resolve().parents[1]/"tests"),pattern))
if not suite.countTestCases() or not unittest.TextTestRunner().run(suite).wasSuccessful():
    raise SystemExit(1)
with tempfile.TemporaryDirectory() as tmp:
    run(tmp,3,1,7,"ppo","auto",worlds=8)
