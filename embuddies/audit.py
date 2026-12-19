"""Paired, deterministic tracking control across isolated MuJoCo backends."""

from contextlib import nullcontext
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .learn import network
from ._native import tracking_window
from .robot import Reach


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.inference_mode()
def evaluate(xml, folder, backend="rust"):
    folder = Path(folder)
    report = json.loads((folder / "report.json").read_text())
    n, dof = report["eval_worlds"], report["dof"]
    if backend not in ("rust", "warp") or not 1 <= n <= 1024:
        raise ValueError("unexpected backend or world count")
    warp = backend == "warp"
    if not warp and mj.__version__ != "3.3.1":
        raise RuntimeError("Rust reference requires MuJoCo 3.3.1")
    if not warp and n > 128:
        # The Rust batch owns full models per world. Bound CPU memory.
        batch = 128
    else:
        batch = n
    checkpoint = folder / "policy.pt"
    identity = dict(
        xml=digest(xml),
        policy=digest(checkpoint),
        n=n,
        dof=dof,
        seed=report["seed"] + 10000,
        horizon=32,
        decimation=10,
    )
    if report.get("eval_sha256", identity["xml"]) != identity["xml"]:
        raise ValueError("evaluation XML differs from training report")
    if report.get("policy_sha256", identity["policy"]) != identity["policy"]:
        raise ValueError("checkpoint differs from training report")
    targets = np.random.default_rng(identity["seed"]).uniform(-0.7, 0.7, (n, dof))
    device = "cuda" if warp else "cpu"
    with torch.cuda.stream(torch.cuda.Stream()) if warp else nullcontext():
        net = network(dof, dof)
        net.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)["policy"]
        )
        net.eval().to(device)
        if warp:
            from .warp_reach import WarpReach

            env = WarpReach(xml, n)
        else:
            env = Reach([xml] * batch)
        try:
            if len(env.q) != dof:
                raise ValueError("actuator count differs")
            held, windows = [], []
            for start in range(0, n, batch):
                selection = targets[start : start + batch]
                x = env.reset(np.pad(selection, ((0, batch - len(selection)), (0, 0))))
                last, window = [], []
                for _ in range(identity["horizon"]):
                    u = net(
                        torch.as_tensor(x, device=device, dtype=torch.float32)
                    ).tanh()
                    x, _, success = env.step(u if warp else u.numpy())
                    last.append(success)
                    window.append(x[:, :dof])
                if warp:
                    last = torch.stack(last).cpu().numpy()
                    window = torch.stack(window[-5:]).cpu().numpy()
                held.extend(np.all(last[-5:], axis=0)[: len(selection)].tolist())
                windows.append(np.asarray(window[-5:])[:, : len(selection)])
        finally:
            env.close()
    states = np.concatenate(windows, axis=1)
    mask, mae, peak = tracking_window(
        states.ravel().tolist(), targets.astype("f").ravel().tolist(), dof, 5, 0.1
    )
    return dict(
        identity=identity,
        backend=backend,
        version=mj.__version__,
        held=mask,
        positions=states[-1].tolist(),
        held5=sum(mask),
        mae=mae,
        peak=peak,
        step_metric_disagreement=np.flatnonzero(np.array(held) != mask).tolist(),
    )


def compare(a, b):
    if a["identity"] != b["identity"] or a["backend"] == b["backend"]:
        raise ValueError("need two backends with matching inputs")
    mismatch = np.flatnonzero(np.asarray(a["held"]) != b["held"]).tolist()
    delta = np.abs(np.asarray(a["positions"]) - b["positions"])
    return dict(
        disagree=mismatch,
        max_delta=float(delta.max()),
        mean_delta=float(delta.mean()),
        **{
            r["backend"]: {k: r[k] for k in ("version", "held5", "mae")} for r in (a, b)
        },
    )


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("xml", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--backend", choices=["rust", "warp"], default="rust")
    args = p.parse_args()
    current = evaluate(args.xml, args.folder, args.backend)
    save(args.folder / (args.backend + ".json"), current)
    other = args.folder / ("rust.json" if args.backend == "warp" else "warp.json")
    if other.exists():
        paired = compare(current, json.loads(other.read_text()))
        save(args.folder / "paired.json", paired)
        print(paired)
    else:
        print(args.backend, current["held5"], current["mae"])
