"""Sample editable families with deterministic retries and initial contact checks."""

from pathlib import Path
from copy import deepcopy
from tempfile import TemporaryDirectory
import shutil
import numpy as np
from .scene import compile_scene, edit


def _reference(scene, folder, count, seed, root=Path("."), attempts=20):
    import mujoco as mj
    if count < 1 or attempts < 1:
        raise ValueError("count and attempts must be positive")
    out = Path(folder)
    out.mkdir(exist_ok=True, parents=True)
    if any((out / f"world_{i:04d}").exists() for i in range(count)):
        raise FileExistsError("batch already exists")
    for i in range(count):
        rng = np.random.default_rng([seed, i])
        with TemporaryDirectory(dir=out) as tmp:
            for k in range(attempts):
                s = deepcopy(scene)
                for spec in s.pop("variations", []):
                    field = spec["field"]
                    if field not in (
                        "pos",
                        "scale",
                        "rgba",
                        "density",
                        "friction",
                        "size",
                        "height",
                        "radius",
                    ):
                        raise ValueError(field)
                    value = np.asarray(rng.uniform(spec["min"], spec["max"])).tolist()
                    s = edit(s, spec["body"], spec.get("part"), **{field: value})
                s["sample"] = dict(seed=seed, index=i, attempt=k)
                m = compile_scene(s, tmp, root)
                d = mj.MjData(m)
                mj.mj_forward(m, d)
                if all(c.dist >= -1e-5 for c in d.contact):
                    shutil.copytree(tmp, out / f"world_{i:04d}")
                    break
            else:
                raise ValueError(
                    f"initial penetration in world {i} after {attempts} attempts"
                )


def generate(scene, folder, count, seed, root=Path("."), attempts=20, *, backend=None):
    """Generate a new batch. The dual wheel retains the old Python MJCF default."""
    import hashlib
    import json
    from . import World, _native

    if backend is None:
        backend = "mujoco" if _native.HAS_MUJOCO else "rust"
    if backend == "mujoco":
        return _reference(scene, folder, count, seed, root, attempts)
    if backend != "rust" or count < 1 or attempts < 1:
        raise ValueError("expected rust or mujoco and positive count and attempts")
    out = Path(folder)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(out)
    source = json.dumps(scene, allow_nan=False, sort_keys=True)
    items = []
    with TemporaryDirectory(dir=out.parent) as stage:
        batch = Path(stage) / "batch"
        batch.mkdir()
        for i in range(count):
            for k in range(attempts):
                raw = _native.sample_scene(source, seed, i, k).encode()
                world = World.load(json.loads(raw), backend="rust")
                try:
                    depth = world.initial_penetration()
                finally:
                    world.close()
                if not np.isfinite(depth) or depth > 1e-5:
                    continue
                folder_name = f"world_{i:04d}"
                (batch / folder_name).mkdir()
                (batch / folder_name / "scene.json").write_bytes(raw)
                items.append(dict(folder=folder_name, attempt=k, penetration=depth,
                                  sha256=hashlib.sha256(raw).hexdigest()))
                break
            else:
                raise ValueError(f"initial penetration in world {i} after {attempts} attempts")
        manifest = dict(schema="emb.family.v1", seed=seed, worlds=items)
        (batch / "family.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
        (batch / "source.json").write_bytes(source.encode())
        if out.exists():
            out.rmdir()  # Only an empty caller-provided directory.
        batch.rename(out)
    return manifest
