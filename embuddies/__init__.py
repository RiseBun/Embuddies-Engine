"""Single writer MuJoCo worlds with independent candidate futures."""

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

    def rollout(self, action_sequences, steps):
        if (
            steps <= 0
            or len(action_sequences) != self.count
            or any(len(seq) != steps for seq in action_sequences)
        ):
            raise ValueError("expected [count, steps, nu]")
        results = self.world._native.rollout(self.snapshot.physics, action_sequences)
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
    def load(cls, path, backend="mujoco", timestep=0.002, seed=1000):
        if backend != "mujoco":
            raise ValueError("RoboCasa owns its Python simulator")
        from ._native import Native

        lib = native_library()
        self = cls()
        self._native = Native(lib, str(Path(path).resolve(strict=True)), timestep)
        self.lock = RLock()
        self.controller, self.task, self.rng = {}, {}, random.Random(seed)
        self.events = deque(maxlen=4096)
        self._epoch = 0
        return self

    def _record(self, event, result):
        tick, epoch, t, q, v = result
        obs = Observation(tick, epoch, t, tuple(q), tuple(v), monotonic_ns())
        self.events.append((event, obs))
        self._epoch = epoch
        return obs

    def observe(self):
        with self.lock:
            return self._record("observe", self._native.observe())

    def step(self, action, *, epoch=None, until=2**64 - 1):
        with self.lock:
            return self._record(
                "step",
                self._native.step(
                    action, self._epoch if epoch is None else epoch, until
                ),
            )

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
