"""Small, controlled visual instruction and predictive learning benchmark."""

from pathlib import Path
from copy import deepcopy
import argparse, json
import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import mujoco as mj
from .robot import chain, compile_scene


class Models(nn.Module):
    def __init__(self, n, words):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, 2, 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(576, 48),
            nn.LayerNorm(48),
        )
        self.target = deepcopy(self.encoder).requires_grad_(False)
        self.word = nn.Embedding(words, 48)
        self.policy = nn.Sequential(
            nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, n), nn.Tanh()
        )
        self.future = nn.Sequential(
            nn.Linear(48 + 3 * n, 96), nn.SiLU(), nn.Linear(96, 48)
        )
        self.dynamics = nn.Sequential(
            nn.Linear(3 * n, 96), nn.SiLU(), nn.Linear(96, 2 * n)
        )

    def predict(self, z, state, action):
        sa = torch.cat((state, action), 1)
        return z + self.future(torch.cat((z, sa), 1)), state + self.dynamics(sa)

    def act(self, z, token):
        return self.policy(z * self.word(token))


def fixture(folder):
    scene = chain(2)
    scene.update(camera=[0, 0, 1.1], axes=[1, 0, 0, 0, 1, 0])
    scene["bodies"].append(
        dict(
            id="signal",
            pos=[0, 0, 0.06],
            parts=[
                dict(
                    id="flag",
                    kind="box",
                    size=[0.14, 0.14, 0.04],
                    rgba=[1, 0.02, 0.02, 1],
                )
            ],
        )
    )
    return compile_scene(scene, folder)


class Trial:
    def __init__(self, m, renderer):
        self.m, self.renderer = m, renderer
        self.d = mj.MjData(m)

    def reset(self, i, seed):
        rng = np.random.default_rng(seed)
        self.cue = np.array([1 if i & 1 else -1, 1 if i & 2 else -1])
        self.token = (i // 4) % 2
        self.goal = self.cue * 0.55 * (1 - 2 * self.token)
        self.m.body("signal").pos[:2] = self.cue * 0.22 + rng.uniform(-0.03, 0.03, 2)
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:] = rng.uniform(-0.55, 0.55, 2)
        mj.mj_forward(self.m, self.d)
        return self.observe()

    def observe(self):
        self.renderer.update_scene(self.d, camera="main")
        return self.renderer.render().copy(), np.r_[
            self.d.qpos, 0.1 * self.d.qvel
        ].astype("f")

    def step(self, a):
        self.d.ctrl[:] = a
        mj.mj_step(self.m, self.d, nstep=25)
        mj.mj_forward(self.m, self.d)
        return self.observe()


WORDS = ["match", "mirror"]


def collect(trial, path):
    with h5py.File(path, "w") as f:
        f.attrs["vocabulary"] = json.dumps(WORDS)
        for i in range(64):
            rgb, state = trial.reset(i, 1000 + i)
            g = f.create_group(str(i))
            g.attrs.update(
                instruction=WORDS[trial.token],
                seed=1000 + i,
                dt=trial.m.opt.timestep * 25,
            )
            ims, qs, acts = [rgb], [state], []
            rng = np.random.default_rng(i)
            for j in range(10):
                a = trial.goal if i < 40 else rng.uniform(-0.8, 0.8, 2)
                rgb, state = trial.step(a)
                ims.append(rgb)
                qs.append(state)
                acts.append(a)
            g["rgb"] = np.array(ims)
            g["state"] = np.array(qs)
            g["action"] = np.array(acts, dtype="f")
            g.attrs["expert"] = i < 40


def load(path, device):
    with h5py.File(path) as f:
        vocab = json.loads(f.attrs["vocabulary"])
        seq = list(f.values())

        def cat(k):
            return torch.as_tensor(np.stack([g[k][:] for g in seq]), device=device)

        rgb = cat("rgb").permute(0, 1, 4, 2, 3).float() / 255.0
        states = cat("state")
        actions = cat("action")
        tokens = torch.tensor(
            [vocab.index(g.attrs["instruction"]) for g in seq], device=device
        )
        expert = torch.tensor([bool(g.attrs["expert"]) for g in seq], device=device)
        return rgb, states, actions, tokens, expert


def train(path, device, steps):
    rgb, s, a, t, e = load(path, device)
    net = Models(a.shape[-1], len(WORDS)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for k in range(steps):
        i = torch.randint(len(s), (96,), device=device)
        j = torch.randint(a.shape[1], (96,), device=device)
        z = net.encoder(rgb[i, j])
        with torch.no_grad():
            target = net.target(rgb[i, j + 1])
        future, state = net.predict(z, s[i, j], a[i, j])
        u = net.act(z, t[i])
        loss = (
            100 * F.mse_loss(future, target)
            + 8 * F.mse_loss(state, s[i, j + 1])
            + 10 * ((u - a[i, j]).square() * e[i, None]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p, q in zip(net.target.parameters(), net.encoder.parameters()):
                p.lerp_(q, 0.02)
    return net.eval()


@torch.no_grad()
def evaluate(net, trial, device):
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    def encode(im, encoder):
        return encoder(tensor(im).permute(2, 0, 1)[None] / 255.0)

    scores = {}
    for mode in ["policy", "swap_instruction", "blank", "model_plan"]:
        hits = 0
        errors = []
        for i in range(32):
            rgb, s = trial.reset(i, 5000 + i)
            for j in range(12):
                z = encode(rgb if mode != "blank" else rgb * 0, net.encoder)
                state = tensor(s)[None]
                tok = torch.tensor(
                    [trial.token ^ int(mode == "swap_instruction")], device=device
                )
                u = net.act(z, tok)
                if mode == "model_plan":
                    # Planning gets the target, unlike the camera policy.
                    actions = torch.cartesian_prod(
                        *[torch.linspace(-0.9, 0.9, 7, device=device)] * 2
                    )
                    x = state.expand(len(actions), -1)
                    for _ in range(3):
                        x = x + net.dynamics(torch.cat([x, actions], 1))
                    cost = (x[:, :2] - tensor(trial.goal)).square().sum(1) + 0.1 * x[
                        :, 2:
                    ].square().sum(1)
                    u = actions[cost.argmin()].view(1, -1)
                pred, ns = net.predict(z, state, u)
                if mode == "policy":
                    baseline = encode(rgb, net.target)
                rgb, s = trial.step(u[0].cpu().numpy())
                if mode == "policy":
                    target = encode(rgb, net.target)
                    errors.append(
                        torch.stack(
                            [
                                (pred - target).square().mean(),
                                (baseline - target).square().mean(),
                                (z - target).square().mean(),
                                (ns - tensor(s)).abs().mean(),
                                (state - tensor(s)).abs().mean(),
                            ]
                        )
                    )
            hits += int(np.max(abs(s[:2] - trial.goal)) < 0.1)
        scores[mode] = hits
        if errors:
            scores.update(
                zip(
                    [
                        "latent_mse",
                        "frozen_copy_mse",
                        "online_copy_mse",
                        "state_mae",
                        "hold_mae",
                    ],
                    torch.stack(errors).mean(0).tolist(),
                )
            )
    return scores


def run(out, device="cuda", steps=500):
    torch.manual_seed(4)
    out = Path(out)
    m = fixture(out)
    with mj.Renderer(m, height=64, width=64) as renderer:
        trial = Trial(m, renderer)
        path = out / "paired.h5"
        collect(trial, path)
        net = train(path, device, steps)
        torch.save(net.state_dict(), out / "models.pt")
        scores = evaluate(net, trial, device)
        (out / "scores.json").write_text(json.dumps(scores, indent=2))
        print(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    run(**vars(parser.parse_args()))
