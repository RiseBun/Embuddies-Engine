"""Sample editable families with deterministic retries and initial contact checks."""

from pathlib import Path
from copy import deepcopy
from tempfile import TemporaryDirectory
import shutil
import numpy as np
import mujoco as mj
from .scene import compile_scene, edit


def generate(scene, folder, count, seed, root=Path("."), attempts=20):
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
