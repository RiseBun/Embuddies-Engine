"""Depth-guided parallel-jaw tabletop benchmark. Scoring stays outside control."""
import numpy as np
from . import World, _native
from .arm_import import import_arm
from copy import deepcopy


def tabletop(xml,xy=(.46,.08),kind="box",size=.04,density=300):
    s=deepcopy(xml) if isinstance(xml,dict) else import_arm(xml)
    s["name"]="Panda · 深度引导抓取"
    if kind not in ("box","cylinder","sphere") or not .015<=size<=.10:
        raise ValueError("unsupported test geometry")
    part=dict(id="target",kind=kind,density=density,rgba=[.88,.42,.08,1])
    if kind=="box":
        part["size"]=[size]*3
    else:
        part["radius"]=size/2
        if kind=="cylinder":
            part["height"]=size
    s["bodies"].extend([
        dict(id="desk",pos=[.46,0,.22],parts=[
            dict(id="surface",kind="box",size=[.42,.48,.04],rgba=[.31,.34,.37,1])]),
        dict(id="payload",pos=[*xy,.24+size/2],joint=dict(type="free"),parts=[part])])
    s["pick"]=dict(link="link7",tip=[0,0,.2099],fingers=["left_finger","right_finger"],
                   bounds=[[.26,-.23,.24],[.66,.23,.36]],
                   sensor=dict(width=240,height=240,intrinsics=[115,115,119.5,119.5],
                               origin=[.46,0,.49],axes=[[1,0,0],[0,-1,0],[0,0,-1]]))
    return s


def locate(frame,bounds):
    depth=frame["depth"]
    return _native.locate(depth.ravel(),depth.shape[::-1],frame["intrinsics"],
                          frame["origin"],frame["axes"],bounds)


def batch(scenes,workers=4,*,mode=None,cuda_device=None):
    """Independent native worlds, in input order. A miss never drops a trial."""
    if not 1<=len(scenes)<=256:
        raise ValueError("expected 1 to 256 scenes")
    worlds=[]
    specs=[]
    try:
        for scene in scenes:
            cfg=scene["pick"]
            cam=cfg["sensor"]
            w=World.load(scene)
            worlds.append(w)
            specs.append(([cam["width"],cam["height"]],cam["intrinsics"],
                          cam["origin"],cam["axes"],cfg["bounds"],w.joints.index(cfg["link"]),
                          cfg["tip"],[w.joints.index(k) for k in cfg["fingers"]],.115,.10,cfg.get("mode","position") if mode is None else mode))
        logs=_native.pick_batch([w._native for w in worlds],specs,workers,cuda_device)
        return [dict(score(w,s["pick"],log,spec[-1]),
                     physics="emb-cuda" if cuda_device is not None else "emb-dynamics",
                     cuda_device=cuda_device)
                for w,s,log,spec in zip(worlds,scenes,logs,specs,strict=True)]
    finally:
        for w in worlds:
            w.close()


def score(w,cfg,log,mode):
    """Only scoring reads the payload pose and contact partner labels."""
    goal,extent,pixels,status,samples=log
    offset=len(w.joints)+7*w.free_bodies.index("payload")
    initial=w.observe()
    z0=initial.qpos[offset+2]
    rows=[dict(tick=0,q=list(initial.qpos),v=list(initial.qvel),stage="sense",action=None,
               shift=[0.]*3,effort=[0.]*len(w.joints),normal_n=[0.,0.],shear_n=[0.,0.],pad_n=[0.,0.],lift_m=0.,bilateral=False,error=.10)]
    for tick,(stage,action,forces,q,v,pairs,effort,normal,shear,shift) in enumerate(samples,1):
        touching=set()
        for i,j in pairs:
            a,b=w.labels[i][0],w.labels[j][0]
            if "payload" in (a,b):
                touching.add(b if a=="payload" else a)
        held=set(cfg["fingers"])<=touching and "desk" not in touching
        height=q[offset+2]-z0
        rows.append(dict(tick=tick*10,q=q,v=v,action=action,stage=stage,lift_m=height,
                         shift=shift,effort=effort,normal_n=normal,shear_n=shear,bilateral=held,error=abs(.10-height),pad_n=forces))
    success=status=="done" and len(rows)>5 and all(r["lift_m"]>.07 and r["bilateral"] for r in rows[-5:])
    return dict(mode="Panda",grip_mode=mode,frames=rows,branches=[],success=success,
                estimate=goal if pixels else None,extent=extent,pixels=pixels,status=status,
                localization_m=float(np.linalg.norm(np.array(goal)-initial.qpos[offset:offset+3])) if pixels else None)


def run(scene,*,mode=None,cuda_device=None):
    return batch([scene],1,mode=mode,cuda_device=cuda_device)[0]
