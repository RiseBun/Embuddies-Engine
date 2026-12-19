import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from embuddies import native_library
from embuddies.desk import Desk
from embuddies.parallel import benchmark
from embuddies.robot import chain, compile_scene


class ParallelTests(unittest.TestCase):
    def test_same_controls_every_block(self):
        with tempfile.TemporaryDirectory(prefix="并行测试-") as folder:
            compile_scene(chain(3), folder)
            result = benchmark(
                Path(folder) / "world.xml", worlds=4, repeat=10, blocks=8, trials=2
            )
            self.assertEqual(result["physics_steps_per_trial"], 320)
            self.assertLessEqual(result["max_state_error"], 1e-8)

    def test_runtime_override(self):
        lib = native_library()
        with patch.dict("os.environ", MUJOCO_LIB=lib):
            self.assertEqual(native_library(), lib)
        with patch.dict("os.environ", MUJOCO_LIB="missing-library.invalid"):
            self.assertRaises(FileNotFoundError, native_library)

    def test_studio_worker_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            desk = Desk(folder)
            try:
                for invalid in [0, -1, 257, True, 1.5]:
                    self.assertRaises(ValueError, desk.train, "bc", 2, "rust", invalid)
                with patch("embuddies.desk.subprocess.Popen") as worker:
                    desk.train("ppo", 2, "rust", 8)
                    args = worker.call_args.args[0]
                    self.assertEqual(args[args.index("--worlds") + 1], "8")
                    self.assertNotIn("--warp-worlds", args)
            finally:
                desk.close()
