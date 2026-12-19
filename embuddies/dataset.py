"""Position-actuator reaching tasks, with aligned control-rate dataset samples."""

from pathlib import Path
import json, os, tempfile
import h5py
import numpy as np
import mujoco as mj
from . import load_model


class Environment:
    def __init__(self, folder, seed, level=0):
        self.folder = Path(folder)
        self.scene = json.loads((self.folder / "scene.json").read_text())
        self.task = self.scene["task"]
        self.m = m = load_model(self.folder / "world.xml")
        self.d = d = mj.MjData(m)
        if not m.nu or m.nu != len(self.task["goal"]):
            raise ValueError("one goal per driven joint")
        self.idx = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.seed = seed
        self.level = level
        rng = np.random.default_rng(seed)
        self.factor = rng.uniform(1 - 0.25 * level, 1 + 0.25 * level)
        m.geom_friction[:, 0] *= self.factor
        lo, hi = m.actuator_ctrlrange.T
        d.qpos[self.idx] = lo + (hi - lo) * rng.uniform(0, 0.25 * level, m.nu)
        self.goal = np.array(self.task["goal"], float)
        if not np.all((lo <= self.goal) & (self.goal <= hi)):
            raise ValueError("unreachable goal")
        self.n = 0
        mj.mj_forward(m, d)

    def observe(self, renderer=None):
        m, d = self.m, self.d
        forces = np.zeros((m.nbody, 3))
        for i, c in enumerate(d.contact):
            w = np.zeros(6)
            mj.mj_contactForce(m, d, i, w)
            f = c.frame.reshape(3, 3).T @ w[:3]
            a, b = m.geom_bodyid[c.geom]
            forces[a] -= f
            forces[b] += f
        state = dict(
            qpos=d.qpos.copy(),
            qvel=d.qvel.copy(),
            contact_force=forces,
            ncon=d.ncon,
            time=d.time,
        )
        if renderer:
            renderer.update_scene(d, camera="main")
            state["rgb"] = renderer.render().copy()
            renderer.enable_depth_rendering()
            state["depth"] = renderer.render().copy()
            renderer.disable_depth_rendering()
        return state

    def step(self, u):
        m, d = self.m, self.d
        u = np.asarray(u, float)
        lo, hi = m.actuator_ctrlrange.T
        if u.shape != (m.nu,) or not np.all((lo <= u) & (u <= hi)):
            raise ValueError("invalid action")
        d.ctrl[:] = u
        mj.mj_step(m, d, nstep=self.task.get("decimation", 10))
        mj.mj_forward(m, d)
        self.n += 1
        error = (d.qpos[self.idx] - self.goal) / np.maximum(np.abs(self.goal), 1e-6)
        return (
            -float(np.linalg.norm(error)),
            bool(np.max(abs(error)) <= self.task["tolerance"]),
            self.n >= self.task["horizon"],
        )


def record(env, group, policy, render=True):
    renderer = mj.Renderer(env.m, height=120, width=160) if render else None
    try:
        obs = group.create_group("observations")

        def append(g, name, x):
            a = np.asarray(x)
            if name not in g:
                g.create_dataset(
                    name,
                    shape=(0, *a.shape),
                    maxshape=(None, *a.shape),
                    dtype=a.dtype,
                    compression="lzf" if a.ndim > 1 else None,
                )
            ds = g[name]
            ds.resize(len(ds) + 1, 0)
            ds[-1] = a

        state = env.observe(renderer)
        while True:
            for k, v in state.items():
                append(obs, k, v)
            action = policy(state, env.goal.copy())
            reward, success, timeout = env.step(action)
            for name, v in dict(
                actions=action,
                rewards=reward,
                terminated=success,
                truncated=timeout and not success,
            ).items():
                append(group, name, v)
            state = env.observe(renderer)
            if success or timeout:
                for k, v in state.items():
                    append(obs, k, v)
                break
        group.attrs.update(
            seed=env.seed,
            level=env.level,
            friction_multiplier=env.factor,
            success=success,
            num_samples=env.n,
        )
        return success
    finally:
        if renderer:
            renderer.close()


def collect(
    folder, out, episodes=3, seed=0, policy=lambda obs, goal: goal, render=True
):
    folder, out = Path(folder), Path(out)
    if episodes < 1:
        raise ValueError("episodes")
    level = 0.0
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs.update(schema="embuddies.transitions.v1", mujoco=mj.__version__)
            for name in ["scene.json", "world.xml"]:
                f[name] = (folder / name).read_bytes()
            data = f.create_group("data")
            for i in range(episodes):
                env = Environment(folder, seed + i, level)
                ok = record(env, data.create_group(f"demo_{i}"), policy, render)
                level = float(np.clip(level + (0.25 if ok else -0.25), 0, 1))
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
