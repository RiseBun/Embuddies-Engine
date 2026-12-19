"""Train on retargeted demonstrations and test the learned controller in closed loop."""

from pathlib import Path
import argparse, json
import numpy as np
import torch
from torch import nn
import mujoco as mj
import h5py
from .robot import Robot
from .mimic import pose


def run(xml, tip, folder, device="cuda"):
    torch.manual_seed(11)
    folder = Path(folder)
    robot = Robot(xml)
    m = robot.model
    body = m.body(tip).id
    sequences = []
    with h5py.File(folder / "reach.hdf5") as f:
        for key in sorted(f["data"]):
            g = f["data"][key]
            q = g["obs/qpos"][:]
            goals = g["obs/goal"][:]
            actions = g["actions"][:]
            if len(q) != len(actions) or q.shape[1] != m.nq or actions.shape[1] != m.nu:
                raise ValueError("robot mismatch")
            sequences.append((q, goals, actions))
    # Hold out entire trajectories, including their terminal goals.
    train = sequences[::2]
    test = sequences[1::2]

    def features(q, g):
        return np.concatenate([q, g[..., :3, 3]], axis=-1)

    x = np.concatenate([features(q, g) for q, g, u in train])
    y = np.concatenate([u for q, g, u in train])
    if len(test) < 1:
        raise ValueError("need demonstration split")

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    mx, sx = x.mean(0), x.std(0).clip(0.01)
    my, sy = y.mean(0), y.std(0).clip(0.001)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, m.nu),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    s, a = tensor((x - mx) / sx), tensor((y - my) / sy)
    for _ in range(800):
        loss = (model(s) - a).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(
        dict(
            weights=model.state_dict(),
            mx=tensor(mx),
            sx=tensor(sx),
            my=tensor(my),
            sy=tensor(sy),
            drives=robot.names,
        ),
        folder / "bc.pt",
    )

    def errors(learned):
        result = []
        for q, goals, _ in test:
            d = mj.MjData(m)
            if m.nkey:
                mj.mj_resetDataKeyframe(m, d, 0)
            np.testing.assert_allclose(d.qpos, q[0], atol=1e-6)
            for g in goals:
                if learned:
                    obs = (features(d.qpos, g) - mx) / sx
                    u = model(tensor(obs)).detach().cpu().numpy() * sy + my
                else:
                    u = robot.home
                d.ctrl[:] = np.clip(u, robot.low, robot.high)
                mj.mj_step(m, d, nstep=10)
            mj.mj_forward(m, d)
            result.append(
                float(np.linalg.norm(pose(d, body)[:3, 3] - goals[-1, :3, 3]))
            )
        return result

    report = dict(
        home_m=errors(False), policy_m=errors(True), train=len(train), test=len(test)
    )
    print(report)
    (folder / "imitation.json").write_text(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("xml")
    p.add_argument("tip")
    p.add_argument("folder")
    run(**vars(p.parse_args()))
