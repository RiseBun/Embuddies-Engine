"""Portable trajectory replay with no simulator dependencies."""
import gzip
import json
import math
import subprocess
import sys


def delta(x, y):
    if isinstance(y, list):
        if not isinstance(x, list) or len(x) != len(y):
            raise ValueError("shape mismatch")
        return max((delta(a, b) for a, b in zip(x, y)), default=0.)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("nonfinite")
    return abs(x-y)


def compare(exe, cases):
    data = "".join(json.dumps(x)+"\n" for _, x, _ in cases)
    out = subprocess.check_output([exe, "core2"], input=data, text=True, timeout=240).splitlines()
    if not cases or len(out) != len(cases):
        raise ValueError("incomplete replay")
    peak = {}
    failures = []
    for (name, _, ref), line in zip(cases, out):
        actual = json.loads(line)
        for key in ref:
            error = delta(actual[key], ref[key])
            peak[key] = max(peak.get(key, 0.), error)
            if error > 1e-8:
                failures.append((name, key, error))
    print(len(cases), "cases", sum(len(ref.get("states", [])) for _, _, ref in cases), "steps", peak)
    if failures:
        raise ValueError(failures[:12])


if __name__ == "__main__":
    with gzip.open(sys.argv[2], "rt") as f:
        compare(sys.argv[1], json.load(f))
