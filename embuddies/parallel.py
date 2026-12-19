"""Compare one Rust worker against concurrent workers on identical control sequences."""

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from . import native_library
from ._native import Batch
from .robot import chain, compile_scene


def benchmark(path, worlds=8, repeat=100, blocks=40, trials=3):
    if not 2 <= worlds <= 256 or not 1 <= repeat <= 1000 or min(blocks, trials) < 1:
        raise ValueError("invalid parallel benchmark dimensions")
    path = str(Path(path).resolve(strict=True))
    actions = (
        np.random.default_rng(7).uniform(-0.65, 0.65, (blocks, worlds, 3)).tolist()
    )
    lib = native_library()
    serial = Batch(lib, [path], 0.002)
    parallel = Batch(lib, [path] * worlds, 0.002)
    try:

        def run_serial():
            rows = []
            for i in range(worlds):
                serial.reset([True])
                trace = []
                for u in actions:
                    trace.append(serial.step([u[i]], repeat)[0])
                rows.append(trace)
            return list(zip(*rows))

        def run_parallel():
            parallel.reset([True] * worlds)
            return [parallel.step(u, repeat) for u in actions]

        seconds = [[], []]
        peak = 0.0
        runs = [run_serial, run_parallel]
        for k in range(trials):
            traces = [None, None]
            for idx in (k % 2, 1 - k % 2):
                start = perf_counter()
                traces[idx] = runs[idx]()
                seconds[idx].append(perf_counter() - start)
            for a, b in zip(*traces, strict=True):
                for u, v in zip(a, b, strict=True):
                    if u[0] != v[0] or u[2] != v[2]:
                        raise AssertionError("clock disagreement")
                    diff = np.max(np.abs(np.array(u[3:]) - np.array(v[3:])))
                    if not np.isfinite(diff) or diff > 1e-8:
                        raise AssertionError("physics mismatch")
                    peak = max(peak, float(diff))
        before, after = map(median, seconds)
        return dict(
            worlds=worlds,
            physics_steps_per_trial=worlds * blocks * repeat,
            repeat=repeat,
            trials=trials,
            serial_s=before,
            parallel_s=after,
            speedup=before / after,
            max_state_error=peak,
        )
    finally:
        serial.close()
        parallel.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--repeat", type=int, default=100)
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--trials", type=int, default=3)
    args = p.parse_args()
    with TemporaryDirectory() as tmp:
        compile_scene(chain(3), tmp)
        print(json.dumps(benchmark(Path(tmp) / "world.xml", **vars(args)), indent=2))


if __name__ == "__main__":
    main()
