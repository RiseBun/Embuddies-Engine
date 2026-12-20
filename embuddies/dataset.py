"""Position-actuator reaching tasks, with aligned control-rate dataset samples."""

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



class NativeEnvironment:
    """Position goals in Rust joint order. No implicit floor or MJCF conversion."""
    def __init__(self, scene, seed, level):
        from . import ControlInterval, World
        self.scene = scene
        self.seed, self.level, self.n = seed, level, 0
        self.task = task = scene["task"]
        self.goal = np.asarray(task["goal"], dtype=float)
        self.decimation = task.get("decimation", 10)
        if any(type(x) is not int or x < 1 for x in (self.decimation, task["horizon"])):
            raise ValueError("positive horizon and decimation required")
        if not np.isfinite(task["tolerance"]) or task["tolerance"] < 0:
            raise ValueError("invalid tolerance")
        rng = np.random.default_rng(seed)
        self.factor = rng.uniform(1 - .25 * level, 1 + .25 * level)
        self.ids = {}
        self.limits = []
        for i, body in enumerate(scene["bodies"]):
            self.ids[body["id"]] = i
            for part in body["parts"]:
                part["friction"] = part.get("friction", .7) * self.factor
            j = body.get("joint", {})
            if j.get("type") in ("slide", "hinge"):
                lo, hi = j["range"]
                self.limits.append((lo, hi))
                if level and "coupled" not in j:
                    start = j.get("home", 0.)
                    j["home"] = start + (hi - start) * rng.uniform(0, .25 * level)
        if not self.limits or self.goal.shape != (len(self.limits),):
            raise ValueError("one goal per driven joint")
        self.lo, self.hi = np.asarray(self.limits).T
        self.validate(self.goal)
        if self.decimation > 100000:
            raise ValueError("decimation exceeds native control interval")
        self.world = World.load(scene, backend="rust")
        parts = len(self.world.labels)
        self.interval = ControlInterval(self.world.observe(), ((0., 0., 0.),)*parts,
                                        (None,)*parts, (0,)*parts)
        try:
            depth = self.world.initial_penetration()
            if not np.isfinite(depth) or depth > 1e-5:
                raise ValueError("initial penetration after reset")
        except Exception:
            self.world.close()
            raise

    def validate(self, u):
        if u.shape != self.goal.shape or not np.all((self.lo <= u) & (u <= self.hi)):
            raise ValueError("invalid action or unreachable goal")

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
        self.validate(u)
        self.interval = self.world.control_interval(u.tolist(), self.decimation)
        x = self.interval.end
        self.n += 1
        error = (x.qpos[:len(u)] - self.goal) / np.maximum(np.abs(self.goal), 1e-6)
        return (-float(np.linalg.norm(error)), bool(np.max(abs(error)) <= self.task["tolerance"]),
                self.n >= self.task["horizon"])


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
                        ok = record(env, group, policy, render)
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
