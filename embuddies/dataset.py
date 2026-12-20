"""Position-actuator reaching tasks, with aligned control-rate dataset samples."""

from dataclasses import dataclass
from pathlib import Path
import json, os, tempfile
import h5py
import numpy as np
from . import load_model


class Environment:
    def __init__(self, folder, seed, level=0):
        import mujoco as mj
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
        import mujoco as mj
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
        import mujoco as mj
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



@dataclass(frozen=True)
class PositionTrial:
    cumulative_reward: float
    final_reward: float
    success: bool
    truncated: bool
    steps: int
    joints: tuple


class NativeEnvironment:
    """Position goals in Rust joint order. No implicit floor or MJCF conversion."""
    def __init__(self, scene, seed, level):
        from copy import deepcopy
        from . import ControlInterval, World
        self.scene = scene = deepcopy(scene)
        self.seed, self.level, self.n = seed, level, 0
        self.task = task = scene["task"]
        self.goal = np.asarray(task["goal"], dtype=float)
        self.decimation = task.get("decimation", 10)
        hold = task.get("hold_steps", 1)
        if any(type(x) is not int or x < 1 for x in (self.decimation, task["horizon"], hold)):
            raise ValueError("positive horizon and decimation required")
        if not np.isfinite(level) or not 0 <= level <= 1:
            raise ValueError("invalid curriculum level")
        self.next_level = level
        rng = np.random.default_rng(seed)
        self.factor = rng.uniform(1 - .25 * level, 1 + .25 * level)
        self.ids = {}
        for i, body in enumerate(scene["bodies"]):
            self.ids[body["id"]] = i
            for part in body["parts"]:
                part["friction"] = part.get("friction", .7) * self.factor
            j = body.get("joint", {})
            if j.get("type") in ("slide", "hinge"):
                _, hi = j["range"]
                if level and "coupled" not in j:
                    start = j.get("home", 0.)
                    j["home"] = start + (hi - start) * rng.uniform(0, .25 * level)
        if self.goal.ndim != 1:
            raise ValueError("expected goal vector")
        self.goal.setflags(write=False)
        self.world = World.load(scene, backend="rust")
        parts = len(self.world.labels)
        self.interval = ControlInterval(self.world.observe(), ((0., 0., 0.),)*parts,
                                        (None,)*parts, (0,)*parts)
        try:
            self.world._native.begin_position(self.goal.tolist(), task["tolerance"],
                                              task["horizon"], self.decimation, level,
                                              hold, task.get("velocity_tolerance"))
            depth = self.world.initial_penetration()
            if not np.isfinite(depth) or depth > 1e-5:
                raise ValueError("initial penetration after reset")
        except Exception:
            self.world.close()
            raise

    def propose(self, lookahead=8, workers=4):
        """Return the first command, selected index and (return, success) per path."""
        if type(lookahead) is not int or lookahead < 1 or type(workers) is not int or workers < 1:
            raise ValueError("expected positive integer lookahead and workers")
        with self.world.lock:
            return self.world._native.propose_position(lookahead, workers)

    def evaluate(self, paths, *, workers=4):
        """Score position-action paths on independent CPU copies in input order."""
        if type(workers) is not int or not 1 <= workers <= 64:
            raise ValueError("expected 1..64 workers")
        with self.world.lock:
            results = self.world._native.evaluate_position(paths, workers)
        return [PositionTrial(*row[:-1], tuple(row[-1])) for row in results]

    def observe(self, renderer=None):
        x = self.world.observe()
        hits = self.world.contacts()
        forces = np.zeros((len(self.ids), 3))
        for hit in hits:
            forces[self.ids[hit["a"][0]]] -= hit["force"]
            forces[self.ids[hit["b"][0]]] += hit["force"]
        state = dict(qpos=x.qpos, qvel=x.qvel, tick=x.tick, time=x.time,
                     contact_force=forces, ncon=len(hits))
        state.update(self.interval.arrays())
        if renderer:
            frame = self.world.render(width=160, height=120)
            if frame["tick"] != x.tick:
                raise RuntimeError("misaligned image")
            state.update({k: frame[k] for k in ("rgb", "depth", "part_id", "normal")})
            self.camera = {k: frame[k] for k in ("intrinsics", "origin", "axes")}
            self.camera["labels"] = json.dumps(frame["camera_labels"])
        return state

    def step(self, u):
        u = np.asarray(u, dtype=float)
        if u.ndim != 1:
            raise ValueError("invalid action")
        from . import ControlInterval
        with self.world.lock:
            (frame, rows), score = self.world._native.position_step(u.tolist())
            end = self.world._record("position_step", frame)
            self.interval = ControlInterval._decode(end, rows)
            reward, success, truncated, self.n, self.next_level = score
            return reward, success, truncated


def _sources(folder):
    import hashlib
    manifest = folder / "family.json"
    if not manifest.exists():
        return [(folder / "scene.json").read_bytes()]
    meta = json.loads(manifest.read_bytes())
    if meta["schema"] != "emb.family.v1" or not meta["worlds"]:
        raise ValueError("invalid family")
    sources = []
    for i, item in enumerate(meta["worlds"]):
        name = f"world_{i:04d}"
        raw = (folder / name / "scene.json").read_bytes()
        if item["folder"] != name or hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"family checksum mismatch in {name}")
        sources.append(raw)
    return sources


def record(env, group, policy, render=True):
    renderer = None
    if render:
        if isinstance(env, NativeEnvironment):
            renderer = True
        else:
            import mujoco as mj
            renderer = mj.Renderer(env.m, height=120, width=160)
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
            if isinstance(policy, str) and policy == "shooting":
                action, choice, candidates = env.propose()
                append(group, "proposal_index", choice)
                append(group, "proposal_returns", [x[0] for x in candidates])
                append(group, "proposal_success", [x[1] for x in candidates])
            else:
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
        if renderer is not None and renderer is not True:
            renderer.close()


def collect(
    folder, out, episodes=3, seed=0, policy=lambda obs, goal: goal, render=True, *, backend='auto'
):
    folder, out = Path(folder), Path(out)
    if episodes < 1:
        raise ValueError("episodes")
    if backend == "auto":
        backend = "mujoco" if (folder / "world.xml").exists() else "rust"
    if backend not in ("rust", "mujoco"):
        raise ValueError("unknown backend")
    native = backend == "rust"
    if not callable(policy) and not (native and isinstance(policy, str) and policy == "shooting"):
        raise ValueError("expected a callable or the Rust shooting policy")
    if native:
        if out.exists():
            raise FileExistsError(out)
        sources = _sources(folder)
    else:
        import mujoco as mj
    level = 0.0
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs.update(schema="embuddies.transitions.v1", backend=backend)
            if native:
                f.attrs["world_count"] = len(sources)
            else:
                f.attrs["mujoco"] = mj.__version__
                for name in ["scene.json", "world.xml"]:
                    f[name] = (folder / name).read_bytes()
            data = f.create_group("data")
            for i in range(episodes):
                group = data.create_group(f"demo_{i}")
                if native:
                    index = i % len(sources)
                    env = NativeEnvironment(json.loads(sources[index]), seed + i, level)
                    try:
                        group.attrs.update(interval_parts=json.dumps(env.world.labels),
                                           impulse_units="N s", interval_steps=env.decimation)
                        group.attrs.update(world_index=index, joints=json.dumps(env.world.joints),
                                           bodies=json.dumps(list(env.ids)),
                                           free_bodies=json.dumps(env.world.free_bodies))
                        group["scene.json"] = json.dumps(env.scene, allow_nan=False)
                        if isinstance(policy, str):
                            group.attrs.update(planner="rust.shooting.v1", lookahead=8)
                        record(env, group, policy, render)
                        level = env.next_level
                        group.attrs.update(next_level=env.next_level,
                                           task_runtime="rust.position.v1")
                        if render:
                            group.create_group("camera").attrs.update(env.camera)
                    finally:
                        env.world.close()
                else:
                    env = Environment(folder, seed + i, level)
                    ok = record(env, group, policy, render)
                    level = float(np.clip(level + (0.25 if ok else -0.25), 0, 1))
        if native:
            os.link(tmp, out)
        else:
            os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
