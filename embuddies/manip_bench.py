"""Seeded physical manipulation evaluation. One atomic record per trial."""

import argparse, json, hashlib, os, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco as mj
from . import _native, manip, scene as compiler
from .manip import TASKS, cell, obj, compile_cell, simulate


def atomic(file, data):
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as f:
        f.write(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1).encode()
        )
    Path(f.name).replace(file)


def sample(kind, seed, stress):
    rng = np.random.default_rng(seed)
    shape = ["box", "sphere", "cylinder"][seed % 3]
    size = rng.uniform(0.033, 0.058) if not stress else rng.uniform(0.053, 0.073)
    xy = [rng.uniform(0.395, 0.47), rng.uniform(-0.14, 0.025)]
    density = rng.uniform(330, 720) if not stress else rng.uniform(900, 1850)
    friction = rng.uniform(0.55, 1.2) if not stress else rng.uniform(0.12, 0.4)
    parts = [obj(shape, size, [0.19, 0.62, 0.88, 1], density, friction)]
    scene = cell(kind, parts, xy)
    if kind == "open":
        drawer = scene["bodies"][-1]
        drawer["joint"]["damping"] = float(
            rng.uniform(3, 10) if not stress else rng.uniform(16, 32)
        )
        for p in drawer["parts"]:
            p.update(friction=friction, density=density)
    return scene


def run(arg):
    out, robot, task, seed, stress, identity = arg
    scene = sample(task, seed, stress)
    key = dict(scene=scene, task=task, seed=seed, stress=stress, identity=identity)
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    record = out / (digest + ".json")
    if record.exists():
        data = json.loads(record.read_text())
        if data["key"] != digest:
            raise ValueError("record mismatch")
        return data
    with tempfile.TemporaryDirectory() as folder:
        start = time.perf_counter()
        m = compile_cell(scene, folder, robot)
        mass = float(m.body("payload").mass[0])
        trace = simulate(folder, scene)
        frames = trace["frames"]
        row = frames[-1]
        data = dict(
            key=digest,
            **key,
            seconds=time.perf_counter() - start,
            oracle_assisted=True,
            payload_kg=mass,
            success=trace["success"],
            steps=len(frames),
            final_m=row["error"],
            lifted=row["carried"],
            lost=row["lost"],
            travel_m=row["travel"],
            peak_bilateral_N=max(min(f["force"][:2]) for f in frames),
            max_height_m=max(f["xyz"][2] for f in frames) - frames[0]["xyz"][2],
        )
        atomic(record, data)
        return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--robot", type=Path, required=True)
    p.add_argument("--seed", type=int, default=120)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    p.add_argument("--stress", action="store_true")
    a = p.parse_args()
    if not 1 <= a.workers <= 16 or a.count < 1 or len(set(a.tasks)) != len(a.tasks):
        p.error("invalid sweep")
    a.out.mkdir(parents=True, exist_ok=True)
    files = [
        Path(f)
        for f in [
            __file__,
            manip.__file__,
            compiler.__file__,
            _native.__file__,
            a.robot,
        ]
    ]
    import xml.etree.ElementTree as ET

    root = ET.parse(a.robot).getroot()
    base = a.robot.parent / root.find("compiler").attrib.get("meshdir", ".")
    files.extend(
        base / p.attrib["file"]
        for p in root.findall("asset/mesh")
        if "file" in p.attrib
    )
    identity = dict(
        mujoco=mj.__version__,
        hashes={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    )
    pending = [
        (a.out, a.robot, t, i, a.stress, identity)
        for i in range(a.seed, a.seed + a.count)
        for t in a.tasks
    ]
    counts = {task: [0, 0] for task in a.tasks}
    with ProcessPoolExecutor(a.workers) as pool:
        for item in pool.map(run, pending):
            c = counts[item["task"]]
            c[0] += int(item["success"])
            c[1] += 1
            print(
                item["seed"],
                item["task"],
                item["success"],
                round(item["final_m"], 5),
                flush=True,
            )
    print(counts)
    atomic(a.out / ("stress.json" if a.stress else "normal.json"), counts)


if __name__ == "__main__":
    main()
