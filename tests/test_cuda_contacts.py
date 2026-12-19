import unittest
from embuddies import _native
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import box, fixture


class CudaContactValidation(unittest.TestCase):
    def test_reject_unsupported_geometry_before_launch(self):
        scene = fixture(.8)
        scene["bodies"][1]["parts"] = [
            dict(id="c", kind="cylinder", radius=.02, height=.06, density=500)]
        with self.assertRaisesRegex(ValueError, "sphere/box"):
            ContactWorld(scene, cuda=True)

    def test_limits(self):
        scene = fixture(.8)
        for n in (0, 4097):
            with self.assertRaisesRegex(ValueError, "4096"):
                ContactWorld(scene, n, cuda=True)
        scene["bodies"].extend(box(f"b{i}",[i,0,0],[.1]*3) for i in range(28))
        with self.assertRaisesRegex(ValueError, "32 sphere"):
            ContactWorld(scene, cuda=True)
        if not _native.HAS_CUDA_KERNEL:
            with self.assertRaisesRegex(RuntimeError, "kernel absent"):
                ContactWorld(fixture(.8), cuda=True)
