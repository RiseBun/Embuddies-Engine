"""A native tabletop trajectory, exported with aligned depth and labels."""
from pathlib import Path
import json

import h5py
import numpy as np
from PIL import Image

from .record import record
from .robot import chain


def demo(folder):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    dest = folder / "trajectory.h5"
    if any((folder / name).exists() for name in ("scene.json","actions.json","rgb.png","trajectory.h5")):
        raise FileExistsError("use a fresh output directory")
    scene = chain(4,0.16)
    scene.update(camera=[0.35,-0.73,0.95],axes=[0.73,0.35,0,-0.31,0.64,0.7])
    for b,color in zip(scene["bodies"],([0.75,0.32,0.08],[0.38,0.5,0.6],[0.62,0.71,0.78],[0.8,0.35,0.07])):
        b["parts"][0].update(rgba=[*color,1])
    scene["bodies"].extend([
        dict(id="table",pos=[0,0,0.04],parts=[
            dict(id="top",kind="box",size=[1.04,0.8,0.08],rgba=[0.15,0.2,0.24,1])]),
        dict(id="mount",pos=[-0.32,0,0.13],parts=[
            dict(id="column",kind="box",size=[0.08,0.08,0.10],rgba=[0.27,0.34,0.43,1])]),
        dict(id="payload",pos=[0.26,0.10,0.15],joint=dict(type="free"),parts=[
            dict(id="block",kind="box",size=[0.10,0.10,0.14],rgba=[0.07,0.45,0.36,1])])
    ])
    actions = [[0.52,-0.82,0.73,-0.35]]*40
    (folder/"scene.json").write_text(json.dumps(scene,indent=2))
    (folder/"actions.json").write_text(json.dumps(actions))
    n=record(folder/"scene.json",actions,dest,stride=10,width=320,height=240)
    with h5py.File(dest) as data:
        Image.fromarray(data["rgb"][-1]).save(folder/"rgb.png")
    print(f"{n} frames written to {dest}")
