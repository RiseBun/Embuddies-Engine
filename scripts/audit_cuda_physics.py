"""Audit the standalone engine. Python is only the test harness."""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from audit_studio_cli import EX, call, run


def verify(binary, root):
    cuda = ["--cuda-physics", "0"]
    linear = EX / "linear.json"
    transfer = EX / "transfer.json"

    def cli(*args):
        return subprocess.check_output([binary, *args], cwd=root)

    def compare(scene, commands, n, stride):
        args = ["batch", scene, commands, "--worlds", str(n), "--stride", str(stride)]
        cpu, gpu = [list(map(json.loads, cli(*args, *mode).splitlines())) for mode in ([], cuda)]
        assert cpu[0].pop("backend") == "cpu" and gpu[0].pop("backend") == "cuda"
        assert cpu[0].pop("device") is None and gpu[0].pop("device") == 0
        assert 1 <= cpu[0].pop("cpu_workers") <= min(n, 64)
        assert gpu[0].pop("cpu_workers") == 0
        assert cpu[0] == gpu[0] and len(cpu) == len(gpu) == 2 + len(json.loads(commands.read_text()))
        errors = dict(qpos=0, qvel=0, impulse=0)
        total = 0
        for i, (a, b) in enumerate(zip(cpu[1:], gpu[1:])):
            assert a["tick"] == b["tick"] == i * stride
            assert len(a["states"]) == len(b["states"]) == n
            for x, y in zip(a["states"], b["states"]):
                assert x["ncon"] == y["ncon"]
                total += x["ncon"]
                for r, s in zip(x["contacts"], y["contacts"], strict=True):
                    assert (r["a"], r["b"]) == (s["a"], s["b"])
                    errors["impulse"] = max(errors["impulse"], math.dist(r["impulse"], s["impulse"]))
                for key in ("qpos", "qvel"):
                    errors[key] = max(errors[key], math.dist(x[key], y[key]))
        print(scene.name, n, total, errors, flush=True)
        return gpu, errors, total

    path = root / "actions.json"
    path.write_text(json.dumps([[[.01 * i] for i in range(16)]] * 30))
    lanes, err, _ = compare(linear, path, 16, 10)
    assert len({s["qpos"][0] for s in lanes[-1]["states"]}) == 16
    assert max(err.values()) < 1e-8
    family = json.loads(transfer.read_text())
    family["variations"] = [
        dict(body="payload", part="payload_shape", field="density", min=300, max=2400),
        dict(body="payload", part="payload_shape", field="friction", min=.015, max=1.),
    ]
    varied = root / "varied.json"
    varied.write_text(json.dumps(family))
    result, err, hits = compare(varied, EX / "transfer-actions.json", 8, 20)
    assert len({tuple(s["qpos"]) for s in result[-1]["states"]}) > 1
    assert hits and max(err.values()) < 1e-7
    # Repeated casts against a rapidly rotating free body, observed in PPO.
    traces = EX.parent / "engine/crates/emb-world/tests/rotating-contact.json"
    for seq in json.loads(traces.read_text()):
        path.write_text(json.dumps([u for u in seq for _ in range(10)]))
        _, err, hits = compare(transfer, path, 1, 1)
        assert hits and max(err.values()) < 1e-7
    # Ensure partial blocks never skip the last world or reuse lane zero.
    for n in (33, 65, 513):
        path.write_text(json.dumps([[[.32 * i / (n - 1)] for i in range(n)]]))
        data, err, _ = compare(linear, path, n, 10)
        assert len({s["qpos"][0] for s in data[-1]["states"]}) == n
        assert max(err.values()) < 1e-8
    for invalid in ([[[0.]]], [[99.]], []):
        path.write_text(json.dumps(invalid))
        fail = subprocess.run([binary, "batch", linear, path, "--worlds", "2", *cuda], capture_output=True)
        assert fail.returncode and not fail.stdout

    def replay(flags):
        rows = []
        with run(binary, transfer, "--actions", EX / "transfer-actions.json", "--stride", "20", *flags) as url:
            s = call(url, "state")
            assert s["physics"] == ("cuda" if flags else "cpu")
            for at in (12, 40, 12, 60):
                if at == 60:
                    assert call(url, "seek", bad=True, rev=s["rev"], to=61)
                    assert call(url, "state")["row"] == s["row"]
                s = call(url, "seek", rev=s["rev"], to=at)
                rows.append(s["row"])
            assert rows[0] == rows[2]
        return rows

    for a, b in zip(replay([]), replay(cuda)):
        for x, y in zip(a["part_impulse"], b["part_impulse"], strict=True):
            assert math.dist(x, y) < 1e-7
        assert math.dist(a["qpos"], b["qpos"]) < 1e-7
    with run(binary, linear, *cuda) as url:
        op = dict(op="part", body="payload", part="disc", value=dict(finish="coat"))
        s = call(url, "edit", rev=0, ops=[op])
        assert s["physics_device"] == 0
        call(url, "seek", rev=1, to=1, action=[.2])
        assert call(url, "seek", bad=True, rev=2, to=2, action=[5])
        s = call(url, "seek", rev=2, to=2, action=[.1])
        call(url, "seek", rev=3, to=0)
        assert call(url, "seek", rev=4, to=2)["row"] == s["row"]

    if "--core" in sys.argv:
        print("Engine-only CUDA batch, contact and playback passed")
        return
    for label, flags in (("cpu", ["--workers", "4"]), ("cuda", cuda)):
        r = json.loads(cli("ppo", linear, linear, label, "--worlds", "32", "--updates", "3", "--seed", "7", *flags))
        assert math.isfinite(r["after"]["mae"])
        assert r["timing_s"]["rounds"] > 0 and all(math.isfinite(t) and t >= 0 for t in r["timing_s"].values())
        if label == "cuda":
            assert r["runner"] == "emb.ppo.cuda.v1" and r["training_transfer_bytes"]
        cli("episodes", linear, label + "-test", "--episodes", "4", "--seed", "5792", "--policy", label)
        print(label, r["before"], r["after"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        verify(Path(sys.argv[1]).resolve(), Path(directory))
