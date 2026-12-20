"""GPU learner comparisons from identical on-policy data, including ragged batches."""
import sys
for name in ("mujoco","bpy","torch","warp","isaaclab"):
    sys.modules[name] = None
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from embuddies._native import RustPpo
from embuddies.robot import chain
from embuddies.dynamics import CudaReach

def check(batch,d,n,h):
    trainers = [RustPpo(d,n,h,21) for _ in range(2)]
    rng = np.random.default_rng(73)
    delta = 0.
    for repeat in range(3):
        for _ in range(h):
            x = rng.normal(size=3*d*n).tolist()
            reward = rng.normal(size=n).tolist()
            for t in trainers:
                t.act(x,.22)
                t.reward(reward)
        a,b=trainers
        before=b.checkpoint()
        try:
            b.update_cuda(batch,float("nan"))
            raise AssertionError("accepted invalid learning rate")
        except ValueError:
            assert before==b.checkpoint()
        left=a.update(.003)
        right=b.update_cuda(batch,.003)
        for l,r in [(left,right),(a.critic_weights(),b.critic_weights()),
                    (np.frombuffer(a.checkpoint()[9:],"<f8"),np.frombuffer(b.checkpoint()[9:],"<f8"))]:
            delta=max(delta,float(np.max(np.abs(np.subtract(l,r)))))
            np.testing.assert_allclose(l,r,atol=2e-9,rtol=2e-9)
        try:
            b.update_cuda(batch,.003)
            raise AssertionError("accepted consumed rollout")
        except ValueError:
            pass
    print(d,n,h,delta,flush=True)
    return dict(joints=d,worlds=n,horizon=h,max_abs_delta=delta)

if __name__=="__main__":
    with TemporaryDirectory() as tmp:
        path=Path(tmp,"env.json")
        path.write_text(json.dumps(chain(3,.15)))
        env=CudaReach([path])
        bad=RustPpo(1,1,2,1)
        for _ in range(2):
            bad.act([0.]*3,.2)
            bad.reward([sys.float_info.max])
        original=bad.checkpoint()
        for _ in range(2):
            try:
                bad.update_cuda(env.batch,.003)
                raise AssertionError("accepted gradient overflow")
            except ValueError as exc:
                assert "diverged" in str(exc) and bad.checkpoint()==original
        rows=[check(env.batch,*args) for args in [(1,1,2),(3,19,15),(12,129,5),(4,256,32)]]
        env.close()
        if len(sys.argv)>1:
            Path(sys.argv[1]).write_text(json.dumps(rows,indent=2))
