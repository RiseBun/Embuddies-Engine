"""Transactional editing for self-contained generated models."""

import json, tempfile, os
from threading import RLock
from pathlib import Path
import numpy as np
import mujoco as mj
from . import World
from ._native import scene_transaction, relocate
from .scene import compile_scene


def change(scene, changes):
    doc, revision = scene_transaction(
        json.dumps(scene, allow_nan=False), json.dumps(changes, allow_nan=False)
    )
    return json.loads(doc), revision


class Session:
    def __init__(self, scene, root=Path(".")):
        self.lock = RLock()
        self.storage = tempfile.TemporaryDirectory()
        self.root = root
        self.scene, self.revision = change(scene, {})
        self.path = Path(self.storage.name) / "v0"
        self.model = compile_scene(self.scene, self.path, root)
        self.world = World.load(
            self.path / "world.xml", timestep=self.model.opt.timestep
        )
        self.version = 0

    def step(self, u, version):
        with self.lock:
            if version != self.version:
                raise ValueError("stale version")
            return self.world.step(u)

    def patch(self, changes, version):
        """Commit only after a fresh model accepts the old full integration state."""
        with self.lock:
            if self.version != version or not changes:
                raise ValueError("stale or empty patch")
            scene, digest = change(self.scene, changes)
            bodies = {b["id"]: b for b in scene["bodies"]}
            if any(
                k in bodies
                and bodies[k].get("joint", {}).get("type") == "free"
                and "pos" in v
                for k, v in changes.items()
            ):
                raise ValueError("free body pose belongs to qpos")
            if any(
                set(v) & {"joint", "parent", "quat"}
                for k, v in changes.items()
                if k in bodies
            ):
                raise ValueError("changing reference frames requires a reset")
            with tempfile.TemporaryDirectory(dir=self.storage.name) as stage:
                stage = Path(stage)
                xml = stage / "world.xml"
                if all(k in bodies and set(v) == {"pos"} for k, v in changes.items()):
                    lib = os.getenv("MUJOCO_LIB") or str(
                        Path(mj.__file__).with_name("libmujoco.so.3.3.1")
                    )
                    xml.write_text(
                        relocate(
                            lib,
                            str(self.path / "world.xml"),
                            [(k, v["pos"]) for k, v in changes.items()],
                        )
                    )
                    m = mj.MjModel.from_xml_path(str(xml))
                else:
                    m = compile_scene(scene, stage, self.root)
                if (m.nq, m.nv, m.nu, m.na) != (
                    self.model.nq,
                    self.model.nv,
                    self.model.nu,
                    self.model.na,
                ):
                    raise ValueError("incompatible layout")
                old = self.world
                state = old.snapshot()
                tick = old.observe().tick
                target = Path(self.storage.name) / f"v{version+1}"
                target.mkdir(exist_ok=True)
                (target / "world.xml").write_bytes(xml.read_bytes())
                candidate = World.load(target / "world.xml", timestep=m.opt.timestep)
                try:
                    candidate._record(
                        "migrate",
                        candidate._native._seed_candidate(tick, state.physics.state),
                    )
                    candidate.controller, candidate.task = state.controller, state.task
                    candidate.rng.setstate(state.rng)
                except Exception:
                    candidate.close()
                    raise
                self.model, self.scene, self.revision, self.world, self.path = (
                    m,
                    scene,
                    digest,
                    candidate,
                    target,
                )
                self.version += 1
                old.close()
                return self.version

    def close(self):
        with self.lock:
            self.world.close()
            self.storage.cleanup()
