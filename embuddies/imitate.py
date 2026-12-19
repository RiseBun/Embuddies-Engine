"""Train on retargeted demonstrations and test the learned controller in closed loop."""

from pathlib import Path
import argparse, json
import numpy as np
import torch
from torch import nn
import h5py
from .mimic import pose


def run(xml, tip, folder, device="cuda"):
    torch.manual_seed(11)
    folder = Path(folder)
    sequences = []
    with h5py.File(folder / "reach.hdf5") as f:
        meta = f["data"].attrs
        native = meta.get("backend") == "rust"
        if native:
            from .mimic import mechanism
            dyn = mechanism(xml)
            if meta["model_sha256"] != dyn.fingerprint:
                raise ValueError("mechanism changed since demonstration")
            names = dyn.names
            point, steps = meta["point"], int(meta["steps"])
            if names != json.loads(meta["drives"]) or tip != meta["tip"] or not 1 <= steps <= 1000:
                raise ValueError("demonstration mismatch")
            nq = nu = len(names)
        else:
            import mujoco as mj
            from .robot import Robot
            robot = Robot(xml)
            names = robot.names
            m = robot.model
            body = m.body(tip).id
            nq, nu = m.nq, m.nu
        for key in sorted(f["data"], key=lambda k: int(k.rsplit("_", 1)[-1])):
            g = f["data"][key]
            if native and not g.attrs["success"]:
                continue
            q = g["obs/qpos"][:]
            goals = g["obs/goal"][:]
            actions = g["actions"][:]
            if len(q) != len(actions) or q.shape[1] != nq or actions.shape[1] != nu:
                raise ValueError("robot mismatch")
            sequences.append((q, goals, actions))
    # Hold out entire trajectories, including their terminal goals.
    train = sequences[::2]
    test = sequences[1::2]

    def features(q, g):
        goal = g[..., :3, :].reshape(*g.shape[:-2], 12) if native else g[..., :3, 3]
        return np.concatenate([q, goal], axis=-1)

    if not test:
        raise ValueError("need at least two successful demonstrations")
    x = np.concatenate([features(q, g) for q, g, u in train])
    y = np.concatenate([u for q, g, u in train])

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    mx, sx = x.mean(0), x.std(0).clip(0.01)
    my, sy = y.mean(0), y.std(0).clip(0.001)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, nu),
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
            drives=names,
            representation="q+pose34" if native else "q+xyz",
            model_sha256=dyn.fingerprint if native else None,
        ),
        folder / "bc.pt",
    )

    saved = torch.load(folder / "bc.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["weights"])
    model.eval()
    mx, sx, my, sy = [saved[k].cpu().numpy() for k in ("mx", "sx", "my", "sy")]

    @torch.no_grad()
    def errors(learned):
        result = []
        for q, goals, _ in test:
            if native:
                current = np.array(dyn.model.reset()[0][1])
                np.testing.assert_allclose(current, q[0], atol=1e-6)
                for g in goals:
                    if learned:
                        obs = (features(current, g) - mx) / sx
                        u = model(tensor(obs)).detach().cpu().numpy() * sy + my
                    else:
                        u = q[0]
                    current = np.array(dyn.model.step([u], steps)[0][1])
                end = dyn.evaluate(tip, current, point=point)["position"]
                result.append(float(np.linalg.norm(end - goals[-1, :3, 3])))
                continue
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
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("xml")
    p.add_argument("tip")
    p.add_argument("folder")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(**vars(p.parse_args()))
