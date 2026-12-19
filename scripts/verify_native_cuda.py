"""Run outside the source tree after installing a CUDA-enabled native wheel."""
import json
import sys
import tempfile
from pathlib import Path
import numpy as np

sys.modules["mujoco"]=None
from embuddies import _native
from embuddies.desk import Desk
from embuddies.learn import run
from embuddies.dynamics import CudaReach, IndependentReach
from embuddies.robot import chain

assert _native.HAS_CUDA_KERNEL and not _native.HAS_MUJOCO
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    scene=root/"arm.json"
    scene.write_text(json.dumps(chain(6)))
    n=257
    rng=np.random.default_rng(824)
    cpu=IndependentReach([scene]*n)
    gpu=CudaReach([scene]*n)
    goals=rng.uniform(-.7,.7,(n,6))
    np.testing.assert_array_equal(cpu.reset(goals),gpu.reset(goals))
    for i in range(32):
        actions=rng.uniform(-1,1,(n,6))
        for a,b in zip(cpu.step(actions),gpu.step(actions),strict=True):
            np.testing.assert_allclose(a,b,atol=1e-6,rtol=0)
    cpu.close()
    gpu.close()
    run(root/"ppo",3,2,7,"ppo","auto",worlds=1024,cuda_physics=True)
    ppo=json.loads((root/"ppo/report.json").read_bytes())
    assert ppo["physics"]=="emb-cuda" and ppo["steps"]==65536 and not ppo["contacts"]
    desk=Desk(root/"studio",runtime="rust")
    try:
        assert desk.summary()["cuda_physics"]
        desk.train("bc",1,"cuda",512)
        proc,folder,_=desk.worker
        if proc.wait(timeout=180)!=0:
            raise RuntimeError((folder/"log").read_text()[-1200:])
        report=desk.job()["report"]
        assert report["physics"]=="emb-cuda" and not report["contacts"]
        if report["device"]=="cuda":
            assert report["exchange"]=="resident" and not report["training_buffers"]["contacts"]
        assert report["steps"]==16384 and report["physics_device"]==ppo["physics_device"]
        desk.simulate(True)
        assert desk.play["frames"][-1]["tick"]==480
        desk.train("bc",1,"cuda_contacts",64,curriculum=True)
        proc,folder,_=desk.worker
        if proc.wait(timeout=180)!=0:
            raise RuntimeError((folder/"log").read_text()[-1200:])
        report=desk.job()["report"]
        if report["device"]=="cuda":
            assert report["exchange"]=="resident" and report["training_buffers"]["contacts"]
        assert report["contacts"] and report["physics"]=="emb-cuda"
        assert report["curriculum"]["group_worlds"]==[64]
        assert report["steps"]==2048 and report["cylinder_proxy"] is None
        assert "cylinder_48" in report["collision_proxies"].values()
        print("CUDA_CONTACT_STUDIO_OK",report["after"])
        print("CUDA_STUDIO_OK",report["physics_device"],report["device"])
    finally:
        desk.close()
