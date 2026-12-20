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
class ControlInterval:
    """Per-part world-space N s and zero-based first substep in World.labels order."""
    end: Observation
    impulse: tuple
    first: tuple
    active_steps: tuple

    @classmethod
    def _decode(cls, end, rows):
        return cls(end, tuple(tuple(x) for x, _, _ in rows),
                   tuple(first for _, first, _ in rows),
                   tuple(count for _, _, count in rows))

    def arrays(self):
        import numpy as np
        return dict(part_impulse=np.asarray(self.impulse, dtype=float).reshape(-1, 3),
                    part_first=np.asarray([-1 if x is None else x for x in self.first], dtype=np.int32),
                    part_steps=np.asarray(self.active_steps, dtype=np.int32))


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



@dataclass(frozen=True)
class Prediction:
    index: int
    qpos: tuple
    qvel: tuple
    tick: int
    contact_steps: int
    peak_impulse: float
    peak_depth: float


class Decision:
    """A single-use native forecast. Use as a context manager to cancel on exit."""
    def __init__(self, world, ticket):
        self._world = world
        self._ticket = ticket
        self.workers = self.rollout_ms = self.steps_during_rollout = None

    def step(self):
        """Execute one frozen prefix action on the live world."""
        w = self._world
        with w.lock:
            return w._record("step", w._native.prefix_step(self._ticket))

    def results(self):
        """Wait without holding the live world lock or Python GIL."""
        rows, self.workers, self.rollout_ms, self.steps_during_rollout = self._ticket.wait()
        return [Prediction(i, tuple(q), tuple(v), tick, contacts, impulse, depth)
                for i, (q, v, tick, contacts, impulse, depth) in enumerate(rows)]

    def commit(self, index):
        """Apply only the first continuation action at the validated boundary."""
        w = self._world
        with w.lock:
            return w._record("step", w._native.commit(self._ticket, index))

    def cancel(self):
        self._ticket.cancel()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cancel()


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


# Metalness and perceptual roughness, shared with the Studio finish presets.
_FINISH = {"auto": (.22,.46), "steel": (.91,.22), "satin": (.72,.42),
           "coat": (.28,.29), "polymer": (.04,.64)}


class World:
    @classmethod
    def load(cls, path, backend=None, timestep=None, seed=1000):
        """Load Engine JSON or URDF with Rust or MJCF with the optional reference backend."""
        from . import _native
        import json

        self = cls()
        if (backend is None or backend == "rust") and not isinstance(path, dict) and Path(path).suffix.lower() == ".urdf":
            path = json.loads(_native.import_urdf(Path(path)))
        is_scene = isinstance(path, dict) or Path(path).suffix.lower() == ".json"
        self.backend = backend or ("rust" if is_scene else "mujoco")
        self.joints = self.labels = self.free_bodies = ()
        self.task = {}
        self._visual = None
        self._camera_gpu = {}
        if self.backend == "rust":
            if not is_scene:
                raise ValueError("Rust expects Engine scene JSON")
            from .contact import compile_physics

            scene = deepcopy(path) if isinstance(path, dict) else json.loads(Path(path).read_bytes())
            if timestep is not None:
                scene["dt"] = timestep
            compiled = compile_physics(scene)
            self.joints, self.labels = tuple(compiled.joints), tuple(compiled.labels)
            self.free_bodies = tuple(name for name, _ in compiled.owners)
            self.task = deepcopy(scene.get("task", {}))
            self._origin = scene.get("camera", [0,-1,0.9])
            self._axes = scene.get("axes", [1,0,0,0,0.6,0.8])
            self._colors = [part.get("rgba", [0.35,0.55,0.8])[:3]
                            for body in scene["bodies"] for part in body["parts"]]
            self._materials = [
                _FINISH[part.get("finish","auto")] for body in scene["bodies"]
                for part in body["parts"]
            ]
            if any(b.get("visuals") for b in scene["bodies"]):
                rig, rgb, finishes, names = _native.VisualRig.from_scene(
                    json.dumps(scene, allow_nan=False), self.joints, self.labels)
                self._visual = (rig, self._colors + rgb, self._materials + finishes, tuple(names))
            self.timestep = compiled.dt
            self._native = compiled.dynamics()
        elif self.backend == "mujoco":
            if is_scene:
                raise ValueError("MuJoCo expects compiled MJCF")
            if not _native.HAS_MUJOCO:
                raise RuntimeError("MJCF needs the reference build. Use Engine JSON or rebuild with --features reference.")
            self.timestep = 0.002 if timestep is None else timestep
            self._native = _native.Native(native_library(), str(Path(path).resolve(strict=True)), self.timestep)
        else:
            raise ValueError("unknown world backend")
        self._scene_visual = self._visual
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

    def attach_visuals(self, surfaces):
        """Replace external surfaces, retaining authored visuals on other bodies."""
        from . import _native
        if self.backend != "rust":
            raise ValueError("visual surfaces require Rust")
        links = {s["body"] for s in surfaces}
        if not links.issubset({k for k,_ in self.labels}):
            raise ValueError("unknown visual mount")
        base, colors, finishes, names = self._scene_visual or (
            None, self._colors, self._materials, self.labels)
        if any(k in links for k, _ in names[len(self.labels):]):
            raise ValueError("edit authored surfaces on this body before attaching replacements")
        free = [(i, self.free_bodies.index(s["body"])) for i,s in enumerate(surfaces)
                if s["body"] in self.free_bodies]
        hidden = [i for i,(k,_) in enumerate(self.labels) if k in links]
        sources = [(self.joints.index(s["body"]) if s["body"] in self.joints else None,
                    s["data"], s["format"], s["scale"], s["quat"], s["pos"]) for s in surfaces]
        names = names + tuple((s["body"],s["name"]) for s in surfaces)
        if len(set(names)) != len(names):
            raise ValueError("duplicate camera labels")
        colors = colors + [list(s["color"]) for s in surfaces]
        finishes = finishes + [_FINISH[s["finish"]] for s in surfaces]
        rig = _native.VisualRig(hidden, sources, free, base)
        with self.lock:
            self._visual = (rig, colors, finishes, names)

    def render(self, width=320, height=240, *, intrinsics=None, origin=None, axes=None,
               shading="sensor", workers=1, shadow_samples=1, visual=False, cuda_device=None, poses=None):
        """Capture the current tick, or a CUDA batch of independent replay poses.

        Replay output has a leading batch dimension and tick=None. Supply full
        qpos rows, including all free-body positions and quaternions.
        """
        import numpy as np

        if self.backend != "rust":
            raise ValueError("use the reference renderer for MJCF")
        from . import _native
        if poses is not None and not isinstance(poses,_native.CameraRows):
            if cuda_device is None or not 1<=len(poses)<=256:
                raise ValueError("expected 1..256 CUDA replay poses")
            poses=np.asarray(poses,dtype=np.float64)
            if poses.ndim!=2 or poses.shape[1]!=len(self.joints)+7*len(self.free_bodies):
                raise ValueError("expected [batch, nq]")
            poses=poses.tolist()
        if shading not in ("sensor","studio"):
            raise ValueError("shading must be sensor or studio")
        if not 1 <= workers <= 32 or not 1 <= shadow_samples <= 16:
            raise ValueError("invalid workers or shadow_samples")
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
            if visual and self._visual is None:
                raise ValueError("attach visual surfaces first")
            rig, colors, materials, names = self._visual if visual else (
                None, self._colors, self._materials, self.labels)
            gpu=None
            if cuda_device is not None:
                if type(cuda_device) is not int or cuda_device<0:
                    raise ValueError("expected nonnegative GPU ordinal")
                if cuda_device not in self._camera_gpu:
                    from . import _native
                    self._camera_gpu[cuda_device]=_native.CudaCamera(cuda_device)
                gpu=self._camera_gpu[cuda_device]
            rgb, depth, ids, normals = self._native.render(
                [width,height], intrinsics, origin, axes, colors,
                materials if shading == "studio" else None, workers, shadow_samples, rig, gpu, poses
            )
            tick = self._native.observe()[0] if poses is None else getattr(poses,"tick",None)
        shape=(() if poses is None else (len(poses),))+(height,width)
        return dict(
            tick=tick, camera_labels=names,
            rgb=np.frombuffer(rgb, "u1").reshape(*shape,3),
            depth=np.frombuffer(depth, "<f4").reshape(*shape),
            part_id=np.frombuffer(ids, "<u2").reshape(*shape),
            normal=np.frombuffer(normals, "<f4").reshape(*shape,3),
            intrinsics=np.array(intrinsics), origin=np.array(origin), axes=np.array(axes)
        )

    def camera_stats(self, cuda_device=0):
        """Return allocated GPU bytes and successful static geometry uploads."""
        with self.lock:
            camera=self._camera_gpu.get(cuda_device)
            if camera is None:
                return None
            name,count,size=camera.stats()
            return dict(device=name,uploads=count,buffer_bytes=size)

    def initial_penetration(self):
        """Maximum initial collider penetration in metres, without advancing time."""
        if self.backend != "rust":
            raise ValueError("requires Rust dynamics")
        with self.lock:
            return self._native.initial_penetration()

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

    def control_interval(self, action, steps, *, effort=None, epoch=None, until=2**64 - 1):
        """Hold one command atomically for 1..100000 ticks. Log only its endpoint.

        The deadline includes the start tick of the last substep. This call
        releases the GIL but serializes writes to this world until completion.
        """
        if self.backend != "rust" or type(steps) is not int or not 1 <= steps <= 100000:
            raise ValueError("expected a native control interval of 1..100000 ticks")
        with self.lock:
            frame, rows = self._native.control_interval(
                action, steps, self._epoch if epoch is None else epoch, until, effort)
            end = self._record("control_interval", frame)
            return ControlInterval._decode(end, rows)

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

    def predict(self, prefix, tails, *, ttl=10.0):
        """Fork candidates asynchronously from the current Rust contact world."""
        if self.backend != "rust":
            raise ValueError("native decision requires a Rust world")
        with self.lock:
            return Decision(self, self._native.predict(prefix, tails, ttl))

    def branch(self, snapshot, count=8):
        return Branches(self, snapshot, count)

    def close(self):
        with self.lock:
            self._camera_gpu = {}
            self._native.close()
