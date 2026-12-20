"""Native joint tracking with a servo baseline. No Python simulator required."""
from pathlib import Path
import argparse
import json
import math
import subprocess
import tempfile

from audit_studio_cli import EX, run, call


def audit(binary, cuda):
    def cli(*args):
        return json.loads(subprocess.check_output([binary, *args]))

    scene = EX / "transfer.json"
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        flags = ["--cuda-physics", "0"] if cuda else []
        results = []
        for mode in ("absolute", "residual"):
            d = root / mode
            report = cli("ppo", scene, scene, d, "--updates", "4", "--worlds", "8",
                         "--goals", "screened", "--controller", mode, *flags)
            assert report["screen"]["tested"] == 32
            assert report["screen"]["replacements"] == report["screen"]["blocked"] > 0
            assert report["evaluation_goals"] == "screened"
            results.append(report)
        args = ["assess", scene, "--worlds", "8", "--policy", root / "absolute",
                "--policy", root / "residual"]
        a = cli(*args, "--workers", "1")
        assert a == cli(*args, "--workers", "4")
        assert a["raw"]["screen"]["replacements"] == 0
        assert a["screened"]["screen"]["path_only"] > 0
        for i, report in enumerate(results):
            score = a["screened"]["policies"][i]
            for field, key in (("normal", "after"), ("stress", "stress_after")):
                r = score[field]
                assert r["completed"] == 8 and not r["failures"]
                assert r["held5"] == report[key]["held5"]
                assert abs(r["mae"] - report[key]["mae"]) < 1e-7
        assert results[1]["before"]["mae"] == a["screened"]["servo"]["normal"]["mae"]
        d = root / "residual"
        sample = cli("rollout", scene, d, root / "actions.json")
        with run(binary, scene, "--policy", d, *flags) as url:
            state = call(url, "state")
            assert state["driver"] == "residual" and state["length"] == 32
            end = call(url, "seek", rev=0, to=32)
            assert math.dist(end["row"]["qpos"][:3], sample["joint_positions"]) < 1e-7
            assert call(url, "seek", bad=True, rev=1, to=33)
            assert call(url, "edit", bad=True, rev=1, ops=[dict(op="goal", value=[2, 2, 2])])
            changed = call(url, "edit", rev=1, ops=[dict(op="goal", value=[.05, 0., 0.])])
            assert changed["at"] == 0
            other = call(url, "seek", rev=2, to=32)
            assert math.dist(other["row"]["qpos"], end["row"]["qpos"]) > .01
            call(url, "undo", rev=3)
            assert call(url, "seek", rev=4, to=32)["row"] == end["row"]
        (d / "policy.emb").write_bytes(b"truncated")
        failed = subprocess.run([binary, *args], capture_output=True)
        assert failed.returncode != 0 and b"checksum" in failed.stderr
        print("tracking audit passed", "cuda" if cuda else "cpu")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    audit(args.binary.resolve(), args.cuda)
