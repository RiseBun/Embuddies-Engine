"""Installed native wheel gate. Supply EMB_PANDA_XML. No reference imports."""
import os
import sys
import tempfile
from pathlib import Path
import json
import numpy as np
import h5py

for name in ("isaaclab", "isaaclab_mimic", "mujoco", "scipy", "warp", "bpy"):
    sys.modules[name] = None

from embuddies import mimic, _native
from embuddies.arm_import import import_arm
from embuddies.imitate import run

assert not _native.HAS_MUJOCO
xml = os.environ["EMB_PANDA_XML"]
tip = "link7"
rng = np.random.default_rng(718)


def random_pose():
    a = np.eye(4)
    r, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    a[:3, :3] = r * np.linalg.det(r)
    a[:3, 3] = rng.normal(size=3)
    return a


path = np.stack([random_pose() for _ in range(32)])
ref, target = random_pose(), random_pose()
np.testing.assert_allclose(mimic.retarget(path, ref, target),
                           mimic.retarget(path, ref, target, "numpy"), atol=1e-12)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    scene = import_arm(xml)
    file = root/"arm.json"
    file.write_text(json.dumps(scene))
    d = mimic.mechanism(file)
    report = mimic.generate(file, tip, root)
    assert report["passed"] == 9
    with h5py.File(root/"reach.hdf5") as f:
        data = f["data"]
        assert data.attrs["total"] == 810
        for ep in data.values():
            q = d.model.reset()[0][1]
            for row, u in zip(ep["obs/qpos"][:], ep["actions"][:], strict=True):
                np.testing.assert_allclose(q, row, atol=1e-12, rtol=0)
                q = d.model.step([u], 10)[0][1]
            end = d.evaluate(tip, q)["position"]
            assert np.linalg.norm(end-ep["obs/goal"][-1,:3,3]) < .001
        demo = data["demo_0/obs/goal"][:]
    serial = mimic.generate(xml, tip, root/"serial", workers=1)
    assert serial == report
    with h5py.File(root/"reach.hdf5") as a, h5py.File(root/"serial/reach.hdf5") as b:
        for key in a["data"]:
            for name in ["actions", "obs/qpos", "obs/goal", "obs/eef_pose"]:
                k = "data/" + key + "/" + name
                np.testing.assert_array_equal(a[k][:], b[k][:])
    before = (root/"reach.hdf5").read_bytes()
    try:
        mimic.generate(file, tip, root, demo, targets=[demo[-1], np.zeros((4,4))])
        raise AssertionError("invalid target accepted")
    except ValueError:
        assert before == (root/"reach.hdf5").read_bytes()
    scene["dt"] = .5*scene.get("dt", .002)
    try:
        run(scene, tip, root, "cpu")
        raise AssertionError("different model accepted")
    except ValueError as exc:
        assert "mechanism changed" in str(exc)
    device = sys.argv[1]
    bc = run(xml, tip, root, device)
    assert bc["test"] == 4 and max(bc["policy_m"]) < .015
    far = demo[-1].copy()
    far[0,3] += 5
    failed = mimic.generate(xml, tip, root, demo, targets=[far])
    assert failed["passed"] == 0
    evidence = dict(device=device, demonstrations=report, held_out=bc, replay_rows=810, parallel_matches_serial=True)
    Path(sys.argv[2]).write_text(json.dumps(evidence, indent=2))
    print("RUST_MIMIC_OK", device, max(report["position_error_m"]), max(bc["policy_m"]))
