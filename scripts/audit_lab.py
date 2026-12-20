"""Validate in-memory training, cancellation, controller changes and portable policies."""
import argparse
import hashlib
import os
import shutil
import subprocess as sp
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from audit_studio_cli import call


@contextmanager
def desktop(exe):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / exe.name
        shutil.copy2(exe, path)
        p = sp.Popen([path, "desktop", "--port", "0"], cwd=folder,
                     env=dict(os.environ, PATH=""), stdout=sp.PIPE, text=True)
        try:
            url = p.stdout.readline().strip()
            assert url.startswith("http://127.0.0.1:")
            yield url
        finally:
            p.terminate()
            p.wait(timeout=10)


def wait(url):
    end = time.monotonic() + 120
    while time.monotonic() < end:
        x = call(url, "lab")
        if x["state"] not in ("training", "stopping"):
            return x
        time.sleep(.05)
    raise TimeoutError("training deadline exceeded")


def check(exe, device):
    params = dict(device=device, seed=7, worlds=4, updates=2)
    with desktop(exe) as url:
        assert call(url, "lab")["state"] == "idle"
        s = call(url, "state")
        call(url, "train", bad=True, rev=s["rev"], **dict(params, worlds=0))
        call(url, "train", rev=s["rev"], **params)
        s = call(url, "seek", rev=s["rev"], to=3)
        done = wait(url)
        assert done["state"] == "ready", done
        assert call(url, "state")["at"] == 3
        pkg = call(url, "checkpoint")
        report = pkg["report"]
        sha = report["policy_sha256"]
        assert hashlib.sha256(bytes.fromhex(pkg["weights"])).hexdigest() == sha
        assert bool(report["gpu"]) == (device == "cuda")
        for kind in ["normal", "stress"]:
            assert len(report[kind]) == 2
            for row in report[kind]:
                assert 0 <= row["held5"] <= 4 and row["mae"] >= 0
        print(device, report["normal"], report["stress"], sha, flush=True)
        job = call(url, "train", rev=s["rev"], **dict(params, updates=500))
        call(url, "train", rev=s["rev"], bad=True, **params)
        call(url, "cancel", id=job["id"]-1, bad=True)
        call(url, "cancel", id=job["id"])
        assert wait(url)["state"] == "cancelled"
        assert call(url, "checkpoint") == pkg
        call(url, "control", mode="policy", rev=s["rev"], sha="stale", bad=True)
        s = call(url, "control", mode="policy", rev=s["rev"], sha=sha)
        assert s["driver"] == "residual" and s["at"] == 0
        trace = call(url, "seek", rev=s["rev"], to=32)
        s = call(url, "control", mode="servo", rev=trace["rev"])
        assert s["at"] == 0 and s["driver"] == "servo"
        s = call(url, "load", rev=s["rev"], builtin="linear")
        call(url, "control", rev=s["rev"], mode="policy", package=pkg, bad=True)
    with desktop(exe) as url:
        rev = call(url, "state")["rev"]
        corrupt = dict(pkg, weights="ff"+pkg["weights"][2:])
        call(url, "control", rev=rev, mode="policy", package=corrupt, bad=True)
        limits = pkg["report"]["contract"]["limits"]
        limits[0] = [-1, 2]
        call(url, "control", rev=rev, mode="policy", package=pkg, bad=True)
        limits[0] = [-1, 1]  # JSON.stringify renders whole-number floats as integers.
        s = call(url, "control", rev=rev, mode="policy", package=pkg)
        replay = call(url, "seek", rev=s["rev"], to=32)
        assert replay["row"] == trace["row"]
    print("Desktop PPO and replay after restart passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    check(args.exe, "cuda" if args.cuda else "cpu")
