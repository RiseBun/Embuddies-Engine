"""Check the standalone tracking trainer, its checkpoint and Studio integration."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from embuddies import _native
from embuddies.desk import Desk
from embuddies.robot import chain
from embuddies.rust_ppo import run


def compare(exe, out):
    env = dict(os.environ, EMB_PYTHON=str(out/"no-python"), PYTHONPATH="")
    def cli(*args):
        p = subprocess.run([exe, *args], env=env, check=True, stdout=subprocess.PIPE)
        return json.loads(p.stdout)

    for length in (14, 16, 18):
        (out/f"arm{length}.json").write_text(json.dumps(chain(3, length/100)), encoding="utf8")
    a, b, c = [out/f"arm{n}.json" for n in (14, 16, 18)]
    py, rust = out/"python", out/"rust"
    run(py, train=[a], test_xml=b, contacts=True, curriculum=True,
        device="cpu", updates=8, seed=77, worlds=7)
    report = cli("ppo", a, b, rust, "--updates", "8", "--seed", "77",
                 "--worlds", "7", "--workers", "3")
    raw = (rust/"policy.emb").read_bytes()
    assert (py/"policy.emb").read_bytes() == raw
    assert report["runner"] == "emb.ppo.cpu.v1"
    for n in ("1", "4"):
        multi = cli("ppo", a, b, out/n, "--also", c, "--updates", "8",
                    "--worlds", "11", "--workers", n)
        assert multi["curriculum"]["groups"] == 2
    for name in ("rounds.jsonl", "policy.emb"):
        assert (out/"1"/name).read_bytes() == (out/"4"/name).read_bytes()
    actor = _native.RustPolicy(raw)
    actions = out/"actions.json"
    replay = cli("rollout", b, rust, actions)
    w = _native.CompiledScene(b.read_bytes()).dynamics()
    goal = json.loads(b.read_bytes())["task"]["goal"]
    for action in json.loads(actions.read_bytes()):
        _, _, _, q, v = w.observe()
        # The serial arms in this audit have limits [-1,1] on every axis.
        obs = np.array(q + [x*.1 for x in v] + goal, dtype=np.float32)
        np.testing.assert_array_equal(action, actor.predict(obs.tolist()))
        w.control_interval(action, 10, 0, 2**64-1)
    np.testing.assert_array_equal(w.observe()[3], replay["joint_positions"])
    print("PPO_PARITY_OK", report["policy_sha256"])
    os.environ["EMB_NATIVE_CLI"] = str(exe)
    desk = Desk(out/"studio", runtime="rust")
    try:
        desk.publish(chain(3), None, "training audit")
        desk.train("rust_ppo", 3, "contacts", 5, True)
        proc, folder, _ = desk.worker
        assert Path(proc.args[0]) == exe
        assert proc.wait(timeout=90) == 0
        job = desk.job()
        assert job["done"] == 3 and job["report"]["runner"] == "emb.ppo.cpu.v1"
        desk.simulate(True)
        assert len(desk.play["frames"]) == 49
        print("STUDIO_NATIVE_PPO_OK", job["report"]["steps"])
    finally:
        desk.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        compare(args.exe.resolve(strict=True), Path(tmp))
