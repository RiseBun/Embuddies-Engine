"""End-to-end native optimizer checks with optional CUDA physics."""
import sys
import tempfile
import os
from pathlib import Path
import json
import time

for lib in ("torch","mujoco","warp","isaaclab","bpy"):
    sys.modules[lib]=None
from embuddies import _native
from embuddies.rust_ppo import run
from embuddies.desk import Desk

out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
results=[]
for seed in [7,11,23]:
    start=time.perf_counter()
    row=run(out/f"seed-{seed}",worlds=16,updates=240,seed=seed,contacts=True)
    row["seconds"]=time.perf_counter()-start
    assert row["after"]["mae"]<row["before"]["mae"]
    results.append(row)
if "--cuda" in sys.argv:
    for cuda in [False,True]:
        row=run(out/("cuda" if cuda else "cpu"),updates=4,worlds=16,
                contacts=True,cuda_physics=cuda,curriculum=True)
        assert len(row["curriculum"]["history"])==4
        results.append(row)
    assert abs(results[-1]["after"]["mae"]-results[-2]["after"]["mae"])<1e-5
with tempfile.TemporaryDirectory() as tmp:
    # Block imports in the training subprocess too.
    site=Path(tmp,"sitecustomize.py")
    site.write_text("import sys\nfor n in ('torch','mujoco','warp','bpy','isaaclab'): sys.modules[n]=None\n")
    os.environ["PYTHONPATH"]=tmp+os.pathsep+os.environ.get("PYTHONPATH","")
    desk=Desk(Path(tmp)/"studio",runtime="rust")
    try:
        desk.train("rust_ppo",4,"contacts",8)
        proc,folder,key=desk.worker
        if proc.wait(timeout=120):
            raise RuntimeError((folder/"log").read_text()[-1000:])
        assert desk.job()["report"]["optimizer"]=="rust-adam"
        desk.simulate(True)
        assert desk.play["frames"][-1]["tick"]==480
        (folder/"policy.emb").write_bytes(b"corrupt")
        try:
            desk.simulate(True)
        except ValueError as exc:
            assert "checksum" in str(exc)
        else:
            raise AssertionError("checksum mismatch accepted")
    finally:
        desk.close()
(out/"summary.json").write_text(json.dumps(results,indent=2))
print("RUST_PPO_OK",[(r["seed"],r["after"]) for r in results])
