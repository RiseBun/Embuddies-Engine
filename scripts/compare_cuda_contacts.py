"""Command sweep. Run with the reference wheel and MuJoCo 3.3.1."""
import tempfile
from pathlib import Path
import sys, json
from embuddies.cuda_contact_audit import fixture
from embuddies.scene import compile_scene
from embuddies import load_model
from embuddies.contact import ContactWorld
import mujoco as mj
import numpy as np

assert mj.__version__ == "3.3.1"
rows=[]
for mu in (.2,.8):
    scene=fixture(mu)
    for b in scene["bodies"]:
        b["parts"][0]["friction"]=mu
    with tempfile.TemporaryDirectory() as t:
        p=Path(t)
        compile_scene(scene,p)
        m=load_model(p/"world.xml")
        assert [m.actuator(i).name for i in range(m.nu)]==["lift","left","right"]
        commands=np.linspace(.012,.027,31)
        data=[mj.MjData(m) for _ in commands]
        sim=ContactWorld(scene,len(commands),cuda=True)
        cpu=ContactWorld(scene,len(commands),workers=4)
        for i in range(51):
            u=[[.002*i,c,c] for c in commands]
            steps=10 if i else 200
            for d,a in zip(data,u):
                d.ctrl[:]=a
                mj.mj_step(m,d,nstep=steps)
            y=sim.step(u,steps)
            z=cpu.step(u,steps)
        for c,r,s,d in zip(commands,y,z,data):
            mj.mj_forward(m,d)
            rows.append(dict(mu=mu,command_m=c,cuda=r["bodies"]["payload"]["pos"][2],
                             cpu=s["bodies"]["payload"]["pos"][2],mujoco=d.body("payload").xpos[2]))
stats={}
for key in ("cpu","mujoco"):
    errors=[abs(r["cuda"]-r[key]) for r in rows]
    stats[key]=dict(agreement=int(sum((r["cuda"]>.21)==(r[key]>.21) for r in rows)),
                    mae_mm=np.mean(errors)*1000,max_mm=max(errors)*1000)
print(sim.device,stats)
Path(sys.argv[1]).write_text(json.dumps(dict(device=sim.device,version=mj.__version__,steps=700,threshold_m=.21,stats=stats,rows=rows),indent=2))

# In this symmetric fixture increasing closure should not collapse the lift.
for mu in (.2, .8):
    heights = [r["cuda"] for r in rows if r["mu"] == mu]
    assert min(np.diff(heights)) >= -.001, (mu, heights)
assert stats["cpu"]["max_mm"] < 1e-4
assert stats["mujoco"]["agreement"] >= 61 and stats["mujoco"]["mae_mm"] < 1.5
