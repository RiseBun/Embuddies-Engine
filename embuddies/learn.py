"""Compact fixed-horizon PPO and behavior cloning reference."""

import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .robot import Reach, chain, compile_scene


def network(n, out):
    return nn.Sequential(
        nn.Linear(3 * n, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, out),
    )


def run(out, dof, updates, seed, mode, device, train=None, test_xml=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, T = 32, 32

    def make(i, length):
        p = out / f"arm{i}"
        compile_scene(chain(dof, length), p)
        return p / "world.xml"

    if updates < 1 or bool(train) != bool(test_xml):
        raise ValueError("positive updates and paired train/test paths required")
    paths = train or [make(i, l) for i, l in enumerate([0.13, 0.15, 0.17, 0.19])]
    if len(paths) > n:
        raise ValueError("at most 32 training models")
    env = Reach([paths[i % len(paths)] for i in range(n)])
    dof = len(env.q)
    test = Reach([test_xml or make(4, 0.16)] * n)
    if env.robot.names != test.robot.names or env.robot.joints != test.robot.joints:
        raise ValueError("incompatible evaluation robot")

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    pi = network(dof, dof).to(device)
    vf = network(dof, 1).to(device)
    optim = torch.optim.Adam([*pi.parameters(), *vf.parameters()], lr=0.003)
    targets = np.random.default_rng(seed + 10000).uniform(-0.7, 0.7, (n, dof))

    @torch.no_grad()
    def evaluate():
        x = test.reset(targets)
        ok = []
        for _ in range(T):
            x, _, done = test.step(pi(tensor(x)).tanh().cpu().numpy())
            ok.append(done)
        return dict(
            held5=int(np.all(ok[-5:], axis=0).sum()),
            mae=float(np.abs(x[:, :dof] - targets).mean()),
        )

    try:
        before = evaluate()
        for k in range(updates):
            x = env.reset(rng.uniform(-0.7, 0.7, (n, dof)))
            buf = []
            optim.param_groups[0]["lr"] = 0.003 * (1 - 0.9 * k / updates)
            std = 0.32 * (1 - 0.85 * k / updates)
            with torch.no_grad():
                for _ in range(T):
                    s = tensor(x)
                    dist = torch.distributions.Normal(pi(s), std)
                    z = dist.sample() if mode == "ppo" else torch.atanh(s[:, -dof:])
                    x, r, _ = env.step(z.tanh().cpu().numpy())
                    buf.append(
                        (s, z, dist.log_prob(z).sum(-1), tensor(r), vf(s).flatten())
                    )
                states, z, old, r, v = [torch.stack(col) for col in zip(*buf)]
                adv = torch.zeros_like(r)
                gae = nxt = torch.zeros_like(r[0])
                for t in reversed(range(T)):
                    gae = r[t] + 0.97 * nxt - v[t] + 0.97 * 0.95 * gae
                    adv[t] = gae
                    nxt = v[t]
                value = (adv + v).flatten()
                adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).flatten()
                states, z, old = states.flatten(0, 1), z.flatten(0, 1), old.flatten()
            for _ in range(4):
                for idx in torch.randperm(n * T, device=device).split(256):
                    pred = pi(states[idx])
                    if mode == "bc":
                        loss = (pred.tanh() - z[idx].tanh()).square().mean()
                    else:
                        logp = (
                            torch.distributions.Normal(pred, std)
                            .log_prob(z[idx])
                            .sum(-1)
                        )
                        ratio = (logp - old[idx]).exp()
                        loss = (
                            -torch.minimum(
                                ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]
                            ).mean()
                            + 0.5
                            * (vf(states[idx]).flatten() - value[idx]).square().mean()
                        )
                    optim.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_([*pi.parameters(), *vf.parameters()], 0.5)
                    optim.step()
        torch.save(dict(policy=pi.state_dict(), dof=dof), out / "policy.pt")
        pi.load_state_dict(
            torch.load(out / "policy.pt", weights_only=True, map_location=device)[
                "policy"
            ]
        )
        result = dict(
            before=before,
            after=evaluate(),
            seed=seed,
            algorithm=mode,
            device=device,
            dof=dof,
            updates=updates,
            steps=n * T * updates,
            eval_worlds=n,
        )
        (out / "report.json").write_text(json.dumps(result, indent=2))
        print(result)
    finally:
        env.close()
        test.close()


if __name__ == "__main__":
    import sys
    from .__main__ import main

    sys.argv.insert(1, "train")
    main()
