"""Replay vectors exported by compare_core2.py on a second platform."""
import gzip
import json
import subprocess
import sys

with gzip.open(sys.argv[2], "rt") as f:
    requests, refs = json.load(f)
if len(requests) != len(refs) or len(refs) != 8448:
    raise ValueError("incomplete fixture")
data = "".join(json.dumps(r) + "\n" for r in requests)
rows = subprocess.check_output([sys.argv[1], "core2"], input=data, text=True, timeout=90).splitlines()
if len(rows) != len(refs):
    raise ValueError("incomplete output")
peak = 0.
for i, (line, ref) in enumerate(zip(rows, refs)):
    row = json.loads(line)
    if i < 8192:
        if requests[i]["mask"] != i or row != ref:
            raise ValueError(i)
    else:
        for key in ref:
            if len(row[key]) != len(ref[key]):
                raise ValueError((i, key))
            for a, b in zip(row[key], ref[key]):
                if not abs(a-b) < 1e-10:
                    raise ValueError((i, key, a, b))
                peak = max(peak, abs(a-b))
print("8192 masks exact, 256 mixed poses, peak", peak)
