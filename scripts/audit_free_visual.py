"""Contact, replay and free-body appearance audit. Run from an installed wheel."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np
from PIL import Image

from embuddies import World
from embuddies.contact import ContactWorld
from embuddies.record import record

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def reference(scene, actions):
    import mujoco as mj
    from embuddies.scene import compile_scene
    assert mj.__version__ == "3.3.1"
    with tempfile.TemporaryDirectory() as tmp:
        model = compile_scene(scene, Path(tmp))
    if all(p["friction"]==0 for b in scene["bodies"] for p in b["parts"]):
        # Frictionless constraints have no tangent rows.
        model.geom_condim[:] = 1
    data = mj.MjData(model)
    z = int(model.joint("payload").qposadr[0])+2
    result = []
    for action in actions:
        data.ctrl[:] = action
        mj.mj_step(model, data)
        assert not data.warning.number.any() and np.isclose(data.time,(len(result)+1)*model.opt.timestep)
        result.append(float(data.qpos[z]))
    return np.array(result)


def verify(binary, folder, use_cuda, compare, slip):
    folder.mkdir()
    scene = json.loads((EXAMPLES/"transfer.json").read_text())
    actions = json.loads((EXAMPLES/"transfer-actions.json").read_text())
    if slip:
        # Match both contact partners: engines use different friction mixing.
        for b in scene["bodies"]:
            for p in b["parts"]:
                p["friction"] = 0.
    folder=folder.resolve()
    def simulate(doc,name, stride="20", commands=EXAMPLES/"transfer-actions.json"):
        src = folder/(name+".json")
        src.write_text(json.dumps(doc))
        return subprocess.check_output(
            [binary,"simulate",src,commands,"--stride",stride],
            env=dict(os.environ, EMB_PYTHON=str(folder/"missing.exe")))
    raw = simulate(scene,"scene")
    stripped = dict(scene,bodies=[{k:v for k,v in b.items() if k!="visuals"} for b in scene["bodies"]])
    assert simulate(stripped,"collision") == raw
    (folder/"trace.jsonl").write_bytes(raw)
    first,*rows = [json.loads(line) for line in raw.splitlines()]
    assert first["joints"]==["lift","left","right"] and first["free_bodies"]==["payload"]
    force_slots = [b for b,p in first["parts"]]
    left,right,table = [force_slots.index(x) for x in ("left","right","table")]
    out = folder/"episode.h5"
    record(scene,actions,out,stride=20,visual=True,cuda_device=0 if use_cuda else None,
           batch_size=8,width=240,height=180,shading="studio",workers=4,shadow_samples=4)
    with h5py.File(out) as h:
        cam = json.loads(h.attrs["camera_labels"])
        assert cam[:len(force_slots)] == json.loads(h.attrs["labels"]) == first["parts"]
        assert len(cam)>len(force_slots)
        np.testing.assert_array_equal(h["tick"][:],[r["tick"] for r in rows])
        for field in ("qpos","qvel","part_impulse"):
            np.testing.assert_allclose(h[field][:],[r[field] for r in rows],rtol=0,atol=1e-10)
        z = h["qpos"][:,5]
        height = z-first["qpos"][5]
        force = np.abs(h["contact_force"][:,[left,right],0])
        assert np.all(force[6:10]>1.)
        if slip:
            assert height.max()<.005
            assert np.all(force[35:40]<.01)
        else:
            assert np.all(height[35:40]>.07)
            assert np.all(force[35:40]>1.)
            assert all(r["part_steps"][table]==0 for r in rows[35:40])
        assert abs(height[-1]) < .002 and rows[-1]["part_steps"][table]>0
        ids = [i+1 for i,(body,_) in enumerate(cam) if body=="payload" and i>=len(force_slots)]
        centers = []
        for frame in h["part_id"]:
            y,x = np.where(np.isin(frame,ids))
            assert len(x)>100
            centers.append(float(y.mean()))
        lift_px = centers[9]-centers[39]
        assert abs(lift_px)<1 if slip else lift_px>20
        np.testing.assert_allclose(h["part_impulse"][:].sum(axis=1),0,atol=1e-10)
        assert all(r["ncon"]>0 for r in rows[6:10])
        check = World.load(json.loads(h["scene_json"][:].tobytes()))
        try:
            for i in (9,39,59):
                view = check.replay_view(h["qpos"][i].tolist())
                try:
                    frame = view.render(240,180,visual=True,shading="studio",workers=4,shadow_samples=4)
                    for key in ("depth","normal","part_id"):
                        np.testing.assert_array_equal(frame[key],h[key][i])
                    assert np.max(abs(frame["rgb"].astype(int)-h["rgb"][i]))<=1
                    if i==39:
                        high=view.render(800,600,visual=True,shading="studio",workers=6,
                                         shadow_samples=16,cuda_device=0 if use_cuda else None)
                        Image.fromarray(high["rgb"]).save(folder/"hold.png")
                finally:
                    view.close()
        finally:
            check.close()
        series = dict(height_mm=(height*1000).tolist(),force_n=force.tolist(),
                      pixel_y=centers,tick=h["tick"][:].tolist())
    metrics=dict(hold_mm=float(height[39]*1000),end_mm=float(height[-1]*1000),
                 pixel_lift=lift_px,hold_force_n=force[39].tolist(),frames=len(rows),
                 camera_labels=cam,contact_labels=first["parts"])
    if compare:
        # Repeat the original command, never interpolate the physical trajectory.
        repeated = [action for action in actions for _ in range(20)]
        commands = folder/"full-rate.json"
        commands.write_text(json.dumps(repeated))
        control = dict(scene,contact_response=dict(time_constant=.02,damping_ratio=1.,cone="pyramid"))
        ref_all = reference(scene,repeated)
        ref = ref_all[19::20]
        metrics["full_rate"]={}
        full={"mujoco_mm":((ref_all-first["qpos"][5])*1000).tolist()}
        for variant,doc in [("default",scene),("pyramid",control)]:
            lines=simulate(doc, variant, "1", commands).splitlines()
            trace=np.array([json.loads(line)["qpos"][5] for line in lines[1:]])
            assert trace.shape == (1200,) and np.isfinite(trace).all()
            if variant=="default":
                np.testing.assert_allclose(trace[19::20],z,atol=1e-10,rtol=0)
            full[variant+"_mm"]=((trace-first["qpos"][5])*1000).tolist()
            err=np.abs(trace-ref_all)*1000
            metrics["full_rate"][variant]=dict(mae_mm=float(err.mean()),maximum_mm=float(err.max()),
                                                 worst_tick=int(err.argmax()+1))
        print(folder.name,"1200 steps",metrics["full_rate"],flush=True)
        (folder/"full-rate-heights.json").write_text(json.dumps(full))
        series["pyramid_mm"]=full["pyramid_mm"][19::20]
        series["mujoco_mm"]=((ref-first["qpos"][5])*1000).tolist()
        metrics.update(reference_hold_mm=series["mujoco_mm"][39],
                       reference_end_mm=series["mujoco_mm"][-1],
                       max_delta_mm=float(1000*max(abs(ref-z))))
        assert abs(ref[39]-z[39]) < .005 and abs(ref[-1]-z[-1]) < .002
    (folder/"series.json").write_text(json.dumps(series))
    print(folder.name,{k:v for k,v in metrics.items() if "labels" not in k},flush=True)
    return metrics

def parallel():
    scene = json.loads((EXAMPLES/"transfer.json").read_text())
    actions = json.loads((EXAMPLES/"transfer-actions.json").read_text())
    opts = dict(width=160,height=120,visual=True,shading="studio",workers=4,shadow_samples=2)
    order = [7,0,3,6,1,4,5,2,7]
    world = World.load(scene)
    batch = ContactWorld(scene,8,cuda=True)
    try:
        initial = batch.snapshot()
        start = batch.render(**opts)
        for action in actions[:40]:
            # Even worlds lift at different rates, odd worlds leave the jaws open.
            controls = [[action[0]*(1-.06*i),*action[1:]] if i%2==0 else [0.,0.,0.] for i in range(8)]
            obs=batch.step(controls,steps=20)
        frame = batch.render(indices=order,**opts)
        assert tuple(order)==frame["indices"] and frame["tick"]==800
        poses = []
        for j,i in enumerate(order):
            arm=obs[i]
            load=arm["bodies"]["payload"]
            pose=list(arm["qpos"])+list(load["pos"])+list(load["quat"])
            poses.append(pose)
            view=world.replay_view(pose)
            try:
                cpu=view.render(**opts)
                for field in ("part_id","normal","depth"):
                    np.testing.assert_array_equal(cpu[field],frame[field][j])
                assert abs(cpu["rgb"].astype(int)-frame["rgb"][j]).max()<=1
            finally:
                view.close()
        z=[float(row["bodies"]["payload"]["pos"][2]) for row in obs]
        assert all((h>.19 if i%2==0 else abs(h-.14)<.001) for i,h in enumerate(z))
        assert len(set(round(h,4) for h in z))==5
        assert batch.observe()==obs
        batch.restore(initial)
        restored=batch.render(**opts)
        for field in ("part_id","rgb","depth","normal"):
            np.testing.assert_array_equal(start[field],restored[field])
        print("FREE_BATCH_OK",batch.device,z,flush=True)
        return dict(device=batch.device,heights=z,indices=order,replay_poses=poses)
    finally:
        batch.release_camera()
        world.close()


def panda(xml, folder):
    from embuddies.arm_import import import_arm
    from embuddies.tabletop import tabletop, run
    skins=[]
    scene=tabletop(import_arm(xml,visuals=skins))
    part=scene["bodies"][-1]
    part["visuals"]=[dict(id="case",kind="bevel",source=dict(kind="box",size=[.04]*3),
                            radius=.002,segments=3,rgba=[.9,.38,.12,1],finish="coat",replaces=["target"])]
    result=run(scene,mode="adaptive")
    assert result["success"] and all(x["bilateral"] for x in result["frames"][-5:])
    world=World.load(scene)
    try:
        world.attach_visuals(skins)
        poses=[result["frames"][i]["q"] for i in (0,-1)]
        origin=np.array([.96,-.62,.71])
        f=np.array([.38,.05,.33])-origin
        f/=np.linalg.norm(f)
        r=np.cross(f,[0.,0.,1.])
        r/=np.linalg.norm(r)
        opts=dict(width=640,height=480,axes=[r,np.cross(f,r),f],origin=origin,visual=True,
                  shading="studio",shadow_samples=4,workers=6)
        rendered=world.render(poses=poses,cuda_device=0,**opts)
        slot=rendered["camera_labels"].index(("payload","case"))+1
        for i,q in enumerate(poses):
            view=world.replay_view(q)
            try:
                image=view.render(**opts)
                for field in ("part_id","depth","normal"):
                    np.testing.assert_array_equal(image[field],rendered[field][i])
                assert abs(image["rgb"].astype(int)-rendered["rgb"][i]).max()<=1
                assert np.count_nonzero(image["part_id"]==slot)>20
                assert np.any(image["part_id"]>slot)
                Image.fromarray(image["rgb"]).save(folder/f"panda-{i}.png")
            finally:
                view.close()
        print("PANDA_FREE_OK",len(skins),result["frames"][-1]["lift_m"],flush=True)
        return dict(arm_meshes=len(skins),bilateral_last_five=True,
                    lift_m=result["frames"][-1]["lift_m"],ticks=result["frames"][-1]["tick"])
    finally:
        world.close()

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("binary",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--cuda",action="store_true")
    ap.add_argument("--reference",action="store_true")
    ap.add_argument("--panda",type=Path)
    args=ap.parse_args()
    if args.panda and not args.cuda:
        ap.error("--panda needs --cuda")
    args.out.mkdir()
    report={key:verify(args.binary.resolve(),args.out/key,args.cuda,args.reference,slip)
            for key,slip in [("grip",False),("slip",True)]}
    if args.cuda:
        report["batch"]=parallel()
    if args.panda:
        report["panda"]=panda(args.panda,args.out)
    (args.out/"report.json").write_text(json.dumps(report,indent=2))
