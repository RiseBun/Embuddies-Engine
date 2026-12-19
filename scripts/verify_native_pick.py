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
    def post(op,params=None):
        r=client.post("/action/"+op,params={"key":s["key"]},headers={"X-Studio":s["nonce"]},json=params or {})
        assert r.status_code==200,r.content[:300]
        return r
    device="cuda" if "--cuda" in sys.argv else "cpu"
    s=post("tabletop",{"device":device,"kind":"box","seed":5241,"density":8000,"mode":"adaptive"}).json()
    trace=s["trace"]
    frames=trace["frames"]
    assert {f["stage"] for f in frames}=={"sense","approach","descend","close","lift","hold"}
    assert trace["success"] and trace["status"]=="done"
    assert trace["localization_m"]<.004
    assert all(f["bilateral"] and f["lift_m"]>.07 for f in frames[-5:])
    with h5py.File(io.BytesIO(post("dataset").content)) as h:
        assert h.attrs["replay_verified"]
        assert h["pick"].attrs["physics"]==("emb-cuda" if device=="cuda" else "emb-dynamics")
        np.testing.assert_allclose(h["qpos"][:],[f["q"] for f in frames[1:]])
        assert h["pick/depth"].shape==(240,240)
        assert h["pick/pad_n"].shape==(len(frames)-1,2)
        assert h["pick"].attrs["grip_mode"]=="adaptive"
        assert h["pick/shift"].shape==(len(frames)-1,3)
        assert h["effort"].shape==(len(frames)-1,9)
        assert -12.<=h["effort"][:,7].min()<-1
        assert np.max(h["pick/normal_n"][:])>2
        print("NATIVE_PICK_OK",frames[-1]["lift_m"],h["qpos"].shape)

from embuddies.tabletop import batch,tabletop
from embuddies.arm_import import import_arm
model=import_arm(os.environ["EMB_PANDA_XML"])
empty=tabletop(model)
empty["pick"]["bounds"]=[[.27,-.18,.24],[.3,-.16,.32]]
heavy=tabletop(model,(.38,-.1),"box",.05,8000)
trials=[empty,heavy,tabletop(model,kind="sphere"),tabletop(model,kind="cylinder")]
parallel=batch(trials,4)
assert parallel==batch(trials,1)
assert parallel[0]["status"]=="insufficient tabletop depth"
assert parallel[1]["status"] in ("lost","miss")
assert [r["success"] for r in parallel]==[False,False,True,True]
print("PICK_ISOLATION_OK")
