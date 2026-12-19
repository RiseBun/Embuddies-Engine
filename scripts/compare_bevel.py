"""Replay unchanged bevel scenes from verify_bevel.py in the reference solver."""
from pathlib import Path
import json
import sys
import tempfile
import mujoco as mj
from embuddies.scene import compile_scene

out=Path(sys.argv[1])
rows=json.loads((out/"results.json").read_bytes())
for row in rows:
    scene=json.loads((out/f"scene{row['segments']}.json").read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        model=compile_scene(scene,Path(tmp))
    d=mj.MjData(model)
    mj.mj_step(model,d,nstep=800)
    row["reference_z"]=float(d.qpos[2])
    assert abs(d.qpos[2]-row["probe_z"])<.001,row
print("BEVEL_REFERENCE",mj.__version__,rows)
(out/"reference.json").write_text(json.dumps(rows,indent=2))
