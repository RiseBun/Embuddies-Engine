import argparse
from pathlib import Path
import numpy as np
import mujoco as mj
import mujoco_warp as mw
import warp as wp
import time, json


def run(xml, count, steps, lab=False):
    if min(count, steps) < 1:
        raise ValueError("positive batch and horizon required")
    wp.init()
    wp.set_device("cuda:0")
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    wm = mw.put_model(m)
    wd = mw.put_data(m, d, nworld=count, nconmax=128, njmax=512)
    lo, hi = m.actuator_ctrlrange.T
    actions = np.linspace(lo, hi, count, dtype=np.float32)
    if not lab:
        wd.ctrl.assign(actions)
    if lab:
        from lab_task import BatchTask
        import torch

        task = json.loads(xml.with_name("scene.json").read_text())["task"]
        ids = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        idx = torch.tensor(ids, device="cuda", dtype=torch.long)
        manager = BatchTask(
            count,
            task["goal"],
            task["tolerance"],
            "cuda:0",
            m.opt.timestep,
            steps,
            wp.to_torch(wd.ctrl),
            m.actuator_ctrlrange,
        )
        manager.start(torch.as_tensor(actions, device="cuda"))
        torch.cuda.synchronize()
        returns = torch.zeros(count, device="cuda")
        done = torch.zeros(count, device="cuda", dtype=torch.bool)

    def advance():
        mw.step(wm, wd)
        wp.synchronize()

    for i in range(steps):
        mw.step(wm, wd)
        if lab:
            wp.synchronize()
            r, t = manager.evaluate(wp.to_torch(wd.qpos).index_select(1, idx))
            returns += r * (~done)
            done |= t
            torch.cuda.synchronize()
        if i == 0:
            wp.synchronize()
            start = time.perf_counter()
    if lab:
        print(
            "Isaac Lab",
            manager.finish(done),
            manager.rewards.active_terms,
            manager.terms.active_terms,
            done.sum().item(),
            float(returns.mean()),
        )
    wp.synchronize()
    elapsed = time.perf_counter() - start
    q = wd.qpos.numpy().copy()
    errors = []
    worst = (-1.0, None)
    for row, u in zip(q, actions):
        mj.mj_resetData(m, d)
        d.ctrl[:] = u
        mj.mj_step(m, d, nstep=steps)
        delta = np.abs(row - d.qpos)
        if not np.isfinite(delta).all():
            raise ValueError(f"nonfinite trajectory at world {len(errors)}")
        peak = int(delta.argmax())
        if delta[peak] > worst[0]:
            worst = (
                delta[peak],
                dict(
                    world=len(errors),
                    qpos=peak,
                    ctrl=u.tolist(),
                    cpu=float(d.qpos[peak]),
                    gpu=float(row[peak]),
                ),
            )
        errors.append(delta[peak])
    print(
        dict(
            device=str(wd.qpos.device),
            version=mj.__version__,
            worlds=count,
            steps=steps,
            seconds_after_first=elapsed,
            max_error=float(max(errors)),
            p99=float(np.quantile(errors, 0.99)),
            failed=int(np.count_nonzero(np.asarray(errors) >= 1e-3)),
            worst=worst[1],
            spread=float(np.ptp(q, axis=0).max()),
        )
    )
    np.testing.assert_array_less(np.asarray(errors), 1e-3)
    return q


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lab", action="store_true")
    p.add_argument("xml", type=Path)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--steps", type=int, default=100)
    a = p.parse_args()
    run(a.xml, a.count, a.steps, a.lab)
