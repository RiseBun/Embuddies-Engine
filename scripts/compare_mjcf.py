"""End-to-end native MJCF checks against MuJoCo, with no reference in the engine."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parents[1]


def check(binary, folder, model, actions, cuda, control_slots=None):
    def run(*args):
        return subprocess.check_output([binary, *args], timeout=180)
    doc = folder/(model.stem + "-converted.json")
    run("mjcf", model, doc)
    scene = json.loads(doc.read_bytes())
    raw = folder/"actions.json"
    raw.write_text(json.dumps(actions.tolist()))
    output = run("simulate", model, raw, "--stride", "1")
    assert output == run("simulate", doc, raw, "--stride", "1")
    states = [json.loads(x) for x in output.splitlines()][1:]
    assert len(states) == len(actions)
    qv = lambda row: row["qpos"]+row["qvel"]
    native = np.array([qv(s) for s in states])
    m = mj.MjModel.from_xml_path(str(model))
    d = mj.MjData(m)
    oracle = []
    for command in actions:
        if m.nu:
            d.ctrl[:] = command if control_slots is None else command[control_slots]
        else:
            # Native unactuated axes have zero-valued input slots.
            assert not np.any(command)
        mj.mj_step(m, d)
        oracle.append(np.r_[d.qpos,d.qvel])
    err = abs(native - oracle)
    metrics = dict(steps=len(states), q=float(err[:,:m.nq].max()), v=float(err[:,m.nq:].max()),
                   warnings=scene["mjcf"]["warnings"])
    np.testing.assert_allclose(native, oracle, rtol=1e-8, atol=1e-8)
    for gpu in ([False, True] if cuda else [False]):
        args = ["--cuda-physics","0"] if gpu else []
        rows = run("batch", model, raw, "--stride", "1", "--worlds", "3", *args)
        lanes = [json.loads(line)["states"] for line in rows.splitlines()[2:]]
        assert len(lanes)==len(states) and all(a==b==c for a,b,c in lanes)
        dev = np.array([qv(a) for a,_,_ in lanes])
        metrics["cuda" if gpu else "parallel"] = float(abs(dev-native).max())
        np.testing.assert_allclose(dev, native, atol=1e-8, rtol=1e-8)
    return metrics


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("exe",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cuda",action="store_true")
    args=parser.parse_args()
    assert mj.__version__=="3.3.1"
    with tempfile.TemporaryDirectory() as dest:
        folder=Path(dest)
        t=np.arange(1200)*.001
        actions=np.stack([.21*np.sin(4*t),.4*np.sin(8*t),.35*np.cos(5*t)],axis=1)
        gantry=ROOT/"examples/gantry.xml"
        result=dict(gantry=check(args.exe,folder,gantry,actions,args.cuda))
        # A custom gravity vector exercises the per-world device settings.
        model=folder/"assembly.xml"
        model.write_text("""<mujoco><option gravity="0 -3 -5" timestep=".001"/>
          <worldbody><include file="arm.xml"/></worldbody>
          <actuator><motor gear="-2" joint="joint"/></actuator></mujoco>""")
        (folder/"arm.xml").write_text("""<mujocoinclude><body name="pendulum" pos="0 0 1">
          <joint axis="1 0 0" name="joint" damping=".07" armature=".01"/>
          <geom type="box" size=".03 .04 .12" pos="0 0 -.13" mass=".5"/>
          </body></mujocoinclude>""")
        result["include"]=check(args.exe,folder,model,actions[:600,:1],args.cuda)
        edit=folder/"patch.json"
        edit.write_text(json.dumps(dict(ops=[dict(op="part",body="rail",part="carriage",value=dict(rgba=[1,0,0,1]))])))
        edited=folder/"edited.json"
        subprocess.check_output([args.exe,"edit",gantry,edit,edited])
        rail=next(b for b in json.loads(edited.read_bytes())["bodies"] if b["id"]=="rail")
        assert rail["parts"][0]["rgba"]==[1,0,0,1]
        args.output.write_text(json.dumps(result,indent=2))
        print(result)


if __name__=="__main__":
    main()
