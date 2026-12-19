"""Single writer Rust and reference worlds with independent candidate futures."""

import os
import random
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import monotonic_ns


@dataclass(frozen=True)
class Observation:
    tick: int
    epoch: int
    time: float
    qpos: tuple
    qvel: tuple
    timestamp_ns: int


@dataclass(frozen=True)
class Snapshot:
    physics: object
    controller: dict
    task: dict
    rng: tuple


@dataclass(frozen=True)
class BranchOutcome:
    index: int
    qpos: tuple


class Branches:
    def __init__(self, world, snapshot, count):
        if not 1 <= count <= 64:
            raise ValueError("branch count outside 1..64")
        self.world, self.snapshot, self.count = world, snapshot, count

    def rollout(self, action_sequences, steps, *, efforts=None):
        if (
            steps <= 0
            or len(action_sequences) != self.count
            or any(len(seq) != steps for seq in action_sequences)
        ):
            raise ValueError("expected [count, steps, nu]")
        native = self.world._native
        if self.world.backend == "rust":
            with self.world.lock:
                native = native.detached()
        if efforts is None:
            results = native.rollout(self.snapshot.physics, action_sequences)
        elif self.world.backend=="rust":
            results = native.rollout(self.snapshot.physics, action_sequences,efforts)
        else:
            raise ValueError("joint effort requires the native backend")
        return [BranchOutcome(i, tuple(q)) for i, q in enumerate(results)]


def load_model(path):
    import mujoco

    path = Path(path).resolve(strict=True)
    if os.name == "nt" and not str(path).isascii():
        text = path.read_text(encoding="utf-8")
        if "file=" in "".join(text.split()):
            raise ValueError("Windows 下带外部资源的模型请放在纯英文路径")
        return mujoco.MjModel.from_xml_string(text)
    return mujoco.MjModel.from_xml_path(str(path))


def native_library():
    """Resolve the exact library used by the Rust CPU runtime."""
    explicit = os.environ.get("MUJOCO_LIB")
    if explicit:
        return str(Path(explicit).expanduser().resolve(strict=True))
    import mujoco

    if mujoco.__version__ != "3.3.1":
        raise RuntimeError(
            "Rust CPU simulation requires mujoco==3.3.1. Isolate Warp in a separate process."
        )
    name = "mujoco.dll" if os.name == "nt" else "libmujoco.so.3.3.1"
    return str(Path(mujoco.__file__).with_name(name).resolve(strict=True))


class World:
    @classmethod
    def load(cls, path, backend=None, timestep=None, seed=1000):
        """Load Engine JSON with Rust or MJCF with the optional reference backend."""
        from . import _native
        import json

        self = cls()
        is_scene = isinstance(path, dict) or Path(path).suffix.lower() == ".json"
        self.backend = backend or ("rust" if is_scene else "mujoco")
        self.joints = self.labels = self.free_bodies = ()
        self.task = {}
        if self.backend == "rust":
            if not is_scene:
                raise ValueError("Rust expects Engine scene JSON")
            from .contact import compile_contact

            scene = deepcopy(path) if isinstance(path, dict) else json.loads(Path(path).read_bytes())
            if timestep is not None:
                scene["dt"] = timestep
            joints, labels, spec = compile_contact(scene)
            self.joints, self.labels = tuple(joints), tuple(labels)
            self.free_bodies = tuple(b["id"] for b in scene["bodies"] if b.get("joint",{}).get("type") == "free")
            self.task = deepcopy(scene.get("task", {}))
            self._origin = scene.get("camera", [0,-1,0.9])
            self._axes = scene.get("axes", [1,0,0,0,0.6,0.8])
            self._colors = [part.get("rgba", [0.35,0.55,0.8])[:3]
                            for body in scene["bodies"] for part in body["parts"]]
            self.timestep = spec[0]
            self._native = _native.Dynamics(*spec)
        elif self.backend == "mujoco":
            if is_scene:
                raise ValueError("MuJoCo expects compiled MJCF")
            if not _native.HAS_MUJOCO:
                raise RuntimeError("MJCF needs the reference build. Use Engine JSON or rebuild with --features reference.")
            self.timestep = 0.002 if timestep is None else timestep
            self._native = _native.Native(native_library(), str(Path(path).resolve(strict=True)), self.timestep)
        else:
            raise ValueError("unknown world backend")
        self.lock = RLock()
        self.controller, self.rng = {}, random.Random(seed)
        self.events = deque(maxlen=4096)
        self._epoch = 0
        return self

    def replay_view(self, qpos):
        """Create an isolated pose view for native sensor rendering."""
        from copy import copy
        if self.backend != "rust":
            raise ValueError("replay_view requires native scene")
        with self.lock:
            view = copy(self)
            view._native = self._native.replay(qpos)
            view.lock = RLock()
            view.controller, view.task = {}, deepcopy(self.task)
            view.events = deque(maxlen=4096)
            view.rng = deepcopy(self.rng)
            view._epoch = 0
            return view

    def render(self, width=320, height=240, *, intrinsics=None, origin=None, axes=None):
        """Render metric depth, part IDs, world normals and shaded RGB at one tick."""
        import numpy as np

        if self.backend != "rust":
            raise ValueError("use the reference renderer for MJCF")
        if origin is None:
            origin = self._origin
        if axes is None:
            right, up = np.asarray(self._axes, dtype=float).reshape(2, 3)
            right = right / np.linalg.norm(right)
            down = -up + (up @ right)*right
            down /= np.linalg.norm(down)
            axes = [right.tolist(), down.tolist(), np.cross(right, down).tolist()]
        if intrinsics is None:
            f = height / (2*np.tan(np.pi/8))
            intrinsics = (f, f, (width-1)/2, (height-1)/2)
        with self.lock:
            rgb, depth, ids, normals = self._native.render(
                [width,height], intrinsics, origin, axes, self._colors
            )
            tick = self._native.observe()[0]
        return dict(
            tick=tick,
            rgb=np.frombuffer(rgb, "u1").reshape(height,width,3),
            depth=np.frombuffer(depth, "<f4").reshape(height,width),
            part_id=np.frombuffer(ids, "<u2").reshape(height,width),
            normal=np.frombuffer(normals, "<f4").reshape(height,width,3),
            intrinsics=np.array(intrinsics), origin=np.array(origin), axes=np.array(axes)
        )

    def contacts(self):
        """Last Rust substep. Force is the mean force on B over this substep."""
        if self.backend != "rust":
            raise ValueError("use the reference sampler for MJCF")
        with self.lock:
            return [dict(a=self.labels[a], b=self.labels[b], point=p, normal=n,
                         depth=d, impulse=j, force=[x/self.timestep for x in j])
                    for a,b,p,n,d,j in self._native.contacts()]

    def _record(self, event, result):
        tick, epoch, t, q, v = result
        obs = Observation(tick, epoch, t, tuple(q), tuple(v), monotonic_ns())
        self.events.append((event, obs))
        self._epoch = epoch
        return obs

    def observe(self):
        with self.lock:
            return self._record("observe", self._native.observe())

    def step(self, action, *, epoch=None, until=2**64 - 1, effort=None):
        """Hold a position target for one tick with optional per-joint N or Nm."""
        with self.lock:
            args=(action, self._epoch if epoch is None else epoch, until)
            if effort is not None:
                if self.backend!="rust":
                    raise ValueError("joint effort requires the native backend")
                return self._record("step",self._native.step(*args,effort=effort))
            return self._record("step",self._native.step(*args))

    def pause(self, paused=True):
        with self.lock:
            return self._record(
                "pause" if paused else "resume", self._native.pause(paused)
            )

    def snapshot(self):
        with self.lock:
            return Snapshot(
                self._native.snapshot(),
                deepcopy(self.controller),
                deepcopy(self.task),
                self.rng.getstate(),
            )

    def restore(self, snapshot):
        with self.lock:
            controller, task = deepcopy(snapshot.controller), deepcopy(snapshot.task)
            rng = random.Random()
            rng.setstate(snapshot.rng)
            obs = self._record("restore", self._native.restore(snapshot.physics))
            self.controller, self.task, self.rng = controller, task, rng
            return obs

    def branch(self, snapshot, count=8):
        return Branches(self, snapshot, count)

    def close(self):
        with self.lock:
            self._native.close()
