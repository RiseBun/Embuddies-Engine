"""Paired control-only comparison using identical resets, with independent score checks."""
from pathlib import Path
import json
import sys
from time import perf_counter
import numpy as np
from embuddies.dataset import NativeEnvironment, _sources


def trial(scene, seed, level, shooting):
    env = NativeEnvironment(scene, seed, level)
    try:
        task = scene["task"]
        goal = np.array(task["goal"])
        n = len(goal)
        streak = 0
        timeline = []
        total = 0.
        for i in range(task["horizon"]):
            start = perf_counter()
            u = env.propose()[0] if shooting else goal
            reward, ok, timeout = env.step(u)
            total += perf_counter() - start
            x = env.interval.end
            q = np.array(x.qpos[:n])
            v = np.abs(x.qvel[:n])
            error = (q-goal)/np.maximum(np.abs(goal), 1e-6)
            np.testing.assert_allclose(reward, -np.linalg.norm(error), rtol=1e-12, atol=1e-14)
            slow = np.all(v <= task.get("velocity_tolerance", np.inf))
            streak = streak+1 if slow and np.max(abs(error)) <= task["tolerance"] else 0
            assert ok == (streak >= task.get("hold_steps", 1))
            assert timeout == (not ok and i+1 == task["horizon"])
            timeline.append(dict(t=x.time, q=q.tolist(), v=v.tolist(), reward=reward))
            if ok or timeout:
                break
        assert env.next_level == float(np.clip(level + (.25 if ok else -.25), 0, 1))
        return dict(ok=ok, steps=len(timeline), ms=total*1000, history=timeline), env.scene
    finally:
        env.world.close()


def audit(folder):
    sources = _sources(folder)
    # These thresholds are slide speeds in m/s. Only this audit uses them.
    report = {}
    for variant in ["entry", "settled"]:
        rows = []
        for i, raw in enumerate(sources):
            scene = json.loads(raw)
            if variant == "settled":
                scene["task"].update(hold_steps=3, velocity_tolerance=[.05])
            if i == 0:
                for mode in (False, True):
                    trial(scene, 17, 0., mode)
            pair = {}
            resets = []
            for mode in ([True, False] if i%2 else [False, True]):
                data, reset = trial(scene, 17+i, min(.25*i, 1.), mode)
                pair["shooting" if mode else "direct"] = data
                resets.append(reset)
            assert resets[0] == resets[1]
            rows.append(pair)
        report[variant] = rows
        for mode in ["direct", "shooting"]:
            runs = [r[mode] for r in rows]
            print(variant, mode, "success", sum(r["ok"] for r in runs),
                  "steps", sum(r["steps"] for r in runs),
                  "ms", round(sum(r["ms"] for r in runs), 2),
                  "mean terminal speed", round(np.mean([r["history"][-1]["v"][0] for r in runs]), 4))
    return report


if __name__ == "__main__":
    result = audit(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False, indent=2))
