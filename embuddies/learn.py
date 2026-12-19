"""Compact fixed-horizon PPO and behavior cloning reference."""

import json, hashlib, os, subprocess, sys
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


def run(
    out,
    dof,
    updates,
    seed,
    mode,
    device,
    train=None,
    test_xml=None,
    warp_worlds=0,
    worlds=None,
    independent=False,
    contacts=False,
    cuda_physics=False,
    host_exchange=False,
    curriculum=False,
):
    if mode=="rust_ppo":
        from .rust_ppo import run as rust_run
        return rust_run(out,dof,updates,seed,mode,device,train,test_xml,warp_worlds,worlds,
                        independent,contacts,cuda_physics,host_exchange,curriculum)
    if mode not in ("ppo","bc"):
        raise ValueError("unknown learning mode")
    from ._native import HAS_MUJOCO
    if host_exchange and not cuda_physics:
        raise ValueError("host exchange requires CUDA physics")
    if cuda_physics:
        if independent or warp_worlds:
            raise ValueError("select one physics backend")
        independent="cuda"
        if worlds is None:
            worlds=1024
    if not HAS_MUJOCO and not warp_worlds and not independent and not contacts:
        if train and any(Path(p).suffix.lower() != ".json" for p in train):
            raise ValueError("native training expects Engine JSON, use the reference build for MJCF")
        contacts = True
    if contacts:
        independent = "cuda_contacts" if cuda_physics else "contacts"
    if curriculum and (not independent or warp_worlds):
        raise ValueError("curriculum requires native Rust physics")
    if independent and warp_worlds:
        raise ValueError("independent and warp are exclusive")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA Torch unavailable. Use --device cpu with the Rust backend."
        )
    maximum=4096 if cuda_physics else 256
    if worlds is not None and (warp_worlds or not 1 <= worlds <= maximum):
        raise ValueError(f"choose Rust --worlds 1..{maximum} or --warp-worlds, never both")
    if warp_worlds and (device != "cuda" or not 1 <= warp_worlds <= 1024):
        raise ValueError("Warp requires 1..1024 worlds and a CUDA PyTorch build")
    if warp_worlds:
        with torch.cuda.stream(torch.cuda.Stream()):
            return _train(
                out,
                dof,
                updates,
                seed,
                mode,
                device,
                train,
                test_xml,
                warp_worlds,
                worlds,
            )
    return _train(
        out, dof, updates, seed, mode, device, train, test_xml, warp_worlds, worlds, independent, host_exchange, curriculum
    )


def _train(out, dof, updates, seed, mode, device, train, test_xml, warp_worlds, worlds, independent=False, host_exchange=False, curriculum=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, T = warp_worlds or worlds or 32, 32

    def make(i, length):
        p = out / f"arm{i}"
        if independent:
            p.mkdir(exist_ok=True)
            path = p / "scene.json"
            path.write_text(json.dumps(chain(dof, length)))
            return path
        compile_scene(chain(dof, length), p)
        return p / "world.xml"

    if updates < 1 or bool(train) != bool(test_xml):
        raise ValueError("positive updates and paired train/test paths required")
    if independent in ("contacts","cuda_contacts") and not train:
        train = [make(0, 0.15)]
    paths = train or [make(i, l) for i, l in enumerate([0.13, 0.15, 0.17, 0.19][:n])]
    evaluation = test_xml or make(4, 0.16)
    eval_digest = hashlib.sha256(Path(evaluation).read_bytes()).hexdigest()
    if len(paths) > n:
        raise ValueError("more models than parallel worlds")
    resident = independent in ("cuda","cuda_contacts") and device=="cuda" and not host_exchange
    if warp_worlds:
        from .warp_reach import WarpReach

        if len(paths) != 1 or device != "cuda" or not test_xml:
            raise ValueError("Warp requires one training model, a test model and cuda")
        env = WarpReach(paths[0], n)
        test = (
            env
            if Path(test_xml).resolve() == Path(paths[0]).resolve()
            else WarpReach(test_xml, n)
        )
    else:
        backend = Reach
        if independent:
            from .dynamics import IndependentReach
            backend = IndependentReach
            if independent=="cuda":
                from .dynamics import CudaReach
                backend=CudaReach
            if independent in ("contacts","cuda_contacts"):
                from .contact import ContactReach
                backend = lambda paths: ContactReach(paths, cuda=independent=="cuda_contacts")
        if resident:
            from .tensor_reach import TensorReach
            backend = lambda paths: TensorReach(paths,contacts=independent=="cuda_contacts")
        env = backend([paths[i % len(paths)] for i in range(n)])
        test = (
            env
            if len(paths) == 1
            and Path(evaluation).resolve() == Path(paths[0]).resolve()
            else backend([evaluation] * n)
        )
    dof = len(env.q)

    def control(a):
        return a if warp_worlds or resident else a.cpu().numpy()

    if env.robot.names != test.robot.names or env.robot.joints != test.robot.joints:
        raise ValueError("incompatible evaluation robot")

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    pi = network(dof, dof).to(device)
    vf = network(dof, 1).to(device)
    optim = torch.optim.Adam([*pi.parameters(), *vf.parameters()], lr=0.003)
    targets = np.random.default_rng(seed + 10000).uniform(-0.7, 0.7, (n, dof))

    course = None
    history = []
    if curriculum:
        from ._native import ReachCurriculum
        course = ReachCurriculum(n, dof, len(paths), seed)

    def perturb(action, drive):
        if drive is None:
            return action
        gain, bias = drive
        return (action * gain + bias).clamp(-1, 1)

    @torch.no_grad()
    def evaluate(drive=None):
        x = test.reset(targets)
        ok = []
        for _ in range(T):
            x, _, done = test.step(control(perturb(pi(tensor(x)).tanh(), drive)))
            ok.append(done)
        if warp_worlds or resident:
            ok = torch.stack(ok).cpu().numpy()
            x = x.cpu().numpy()
        return dict(
            held5=int(np.all(ok[-5:], axis=0).sum()),
            mae=float(np.abs(x[:, :dof] - targets).mean()),
        )

    try:
        before = evaluate()
        if course:
            _, gains, biases = course.stress()
            stress = tensor(gains), tensor(biases)
            stress_before = evaluate(stress)
        for k in range(updates):
            drive = None
            if course:
                levels = course.levels
                goals, gains, biases = course.begin()
                x = env.reset(goals)
                drive = tensor(gains), tensor(biases)
                tail = []
            else:
                x = env.reset(rng.uniform(-0.7, 0.7, (n, dof)))
            buf = []
            optim.param_groups[0]["lr"] = 0.003 * (1 - 0.9 * k / updates)
            std = 0.32 * (1 - 0.85 * k / updates)
            with torch.no_grad():
                for step in range(T):
                    s = tensor(x)
                    dist = torch.distributions.Normal(pi(s), std)
                    z = dist.sample() if mode == "ppo" else torch.atanh(s[:, -dof:])
                    x, r, hit = env.step(control(perturb(z.tanh(), drive)))
                    if course and step >= T - 5:
                        tail.append(hit)
                    buf.append(
                        (s, z, dist.log_prob(z).sum(-1), tensor(r), vf(s).flatten())
                    )
                if course:
                    masks = torch.stack(tail).cpu().numpy() if resident else np.stack(tail)
                    wins = course.finish(masks.astype("u1", copy=False).tobytes())
                    history.append(dict(round=k+1, levels=levels, held5=wins,
                                        timeouts=n-sum(wins), next_levels=course.levels))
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
                for idx in torch.randperm(n * T, device=device).split(max(256, n * 2)):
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
            if k % 5 == 0 or k + 1 == updates:
                p = out / "progress.tmp"
                p.write_text(
                    json.dumps(dict(done=k + 1, total=updates, reward=float(r.mean())))
                )
                p.replace(out / "progress.json")
        torch.save(dict(policy=pi.state_dict(), dof=dof), out / "policy.pt")
        pi.load_state_dict(
            torch.load(out / "policy.pt", weights_only=True, map_location=device)[
                "policy"
            ]
        )
        result = dict(
            contact_response=getattr(env,"contact_response",None),
            collision_proxies=getattr(env,"collision_proxies",{}),
            cylinder_proxy=getattr(env, 'cylinder_proxy', None),
            contacts=independent in ("contacts","cuda_contacts") or not independent,
            eval_sha256=eval_digest,
            policy_sha256=hashlib.sha256((out / "policy.pt").read_bytes()).hexdigest(),
            before=before,
            after=evaluate(),
            seed=seed,
            algorithm=mode,
            device=device,
            dof=dof,
            updates=updates,
            steps=n * T * updates,
            eval_worlds=n,
            exchange="resident" if resident else ("host" if independent in ("cuda","cuda_contacts") else None),
            training_buffers=env.stats() if resident else None,
            physics_device=getattr(env,"physics_device",None),
            physics="emb-cuda" if independent in ("cuda","cuda_contacts") else "emb-dynamics" if independent else "warp" if warp_worlds else "rust",
        )
        if course:
            result["curriculum"] = dict(groups=len(paths), worlds=n, horizon=T,
                group_worlds=[len(range(i,n,len(paths))) for i in range(len(paths))],
                levels=course.levels, history=history, stress_before=stress_before,
                stress_after=evaluate(stress), drive_gain=[.9,1.1], drive_bias=[-.025,.025])
        if hashlib.sha256(Path(evaluation).read_bytes()).hexdigest() != eval_digest:
            raise ValueError("evaluation model changed during training")
        temp_report = out / "report.tmp"
        temp_report.write_text(json.dumps(result, indent=2, allow_nan=False))
        temp_report.replace(out / "report.json")
        print({k:v for k,v in result.items() if k!="curriculum"})
        if course:
            print("Curriculum levels",course.levels,"Stress",result["curriculum"]["stress_after"])
    finally:
        env.close()
        if test is not env:
            test.close()

    if warp_worlds and "EMB_REFERENCE_PATH" in os.environ:
        # Run the CPU model in a clean interpreter. Never mix the two MuJoCo ABIs.
        ref = dict(os.environ, PYTHONPATH=os.environ["EMB_REFERENCE_PATH"])
        audit = [sys.executable, "-m", "embuddies.audit", str(evaluation), str(out)]
        subprocess.run(audit + ["--backend", "warp"], check=True)
        subprocess.run(audit, env=ref, check=True)


if __name__ == "__main__":
    import sys
    from .__main__ import main

    sys.argv.insert(1, "train")
    main()
