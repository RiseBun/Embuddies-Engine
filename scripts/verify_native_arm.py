"""Exercise an installed standalone wheel with user-supplied arm assets."""
import sys
import os
import io
import tempfile
import h5py
import numpy as np
from fastapi.testclient import TestClient

sys.modules["mujoco"]=None
from embuddies.studio import create
from embuddies import _native

assert not _native.HAS_MUJOCO
assert os.environ["EMB_PANDA_XML"]
with tempfile.TemporaryDirectory() as tmp, TestClient(create(tmp,runtime="rust"),base_url="http://localhost:8096") as client:
    s=client.get("/state").json()
    assert s["arm_demo"]
    def post(op):
        r=client.post("/action/"+op,params={"key":s["key"]},headers={"X-Studio":s["nonce"]},json={})
        assert r.status_code==200,r.content[:300]
        return r
    s=post("arm_demo").json()
    assert s["coupled"]=={"8":7} and s["nu"]==9
    frames=s["trace"]["frames"]
    assert len(frames)==51 and s["trace"]["success"]
    assert all(f["bilateral"] and f["lift_m"]>.07 for f in frames[-5:])
    with h5py.File(io.BytesIO(post("dataset").content)) as h:
        assert h.attrs["replay_verified"] and h["rgb"].shape==(50,120,160,3)
        np.testing.assert_allclose(h["qpos"][:],[f["q"] for f in frames[1:]])
        print("NATIVE_PANDA_OK",frames[-1]["lift_m"],h["qpos"].shape)
