"""Compare live camera batches to per-world replay, including CUDA contacts."""
import os
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
from embuddies.arm_import import import_arm
from embuddies.tabletop import tabletop
from embuddies import World
from embuddies.contact import ContactWorld


def run(cuda,output):
    surfaces=[]
    scene=tabletop(import_arm(os.environ["EMB_PANDA_XML"],visuals=surfaces))
    opts=dict(width=160,height=120,origin=[.33,-1.25,.48],
              axes=[[1,0,0],[0,0,-1],[0,1,0]],visual=True,shading="studio",
              shadow_samples=2,workers=3)
    batch=ContactWorld(scene,count=8,workers=4,cuda=cuda)
    batch.attach_visuals(surfaces)
    w=World.load(scene)
    w.attach_visuals(surfaces)
    order=[7,0,4,1,6,2,5,3,7]
    q=scene["task"]["goal"]
    controls=[[q[0]+d]+q[1:] for d in np.linspace(-.52,.52,8)]
    try:
        start=batch.snapshot()
        first=batch.render(**opts)
        obs=batch.step(controls,steps=80)
        moved=batch.render(**opts,indices=order)
        assert moved["tick"]==80 and first["tick"]==0
        assert tuple(order)==moved["indices"]
        assert np.any(moved["part_id"][0]!=moved["part_id"][1])
        for j,i in enumerate(order):
            state=obs[i]
            pose=list(state["qpos"])
            for name in w.free_bodies:
                body=state["bodies"][name]
                pose.extend(body["pos"])
                pose.extend(body["quat"])
            ref=w.replay_view(pose)
            try:
                image=ref.render(**opts)
                for k in ("normal","depth","part_id"):
                    np.testing.assert_array_equal(image[k],moved[k][j])
                assert np.max(abs(image["rgb"].astype(float)-moved["rgb"][j]))<=1
            finally:
                ref.close()
        if output is not None:
            folder=output/("cuda" if cuda else "cpu")
            folder.mkdir(exist_ok=True,parents=True)
            Image.fromarray(first["rgb"][0]).save(folder/"initial.png")
            for j,i in enumerate(order[:8]):
                Image.fromarray(moved["rgb"][j]).save(folder/f"world-{i}.png")
        assert batch.observe()==obs
        batch.restore(start)
        restored=batch.render(**opts)
        assert restored["tick"]==0
        for k in ("part_id","rgb","depth","normal"):
            np.testing.assert_array_equal(first[k],restored[k])
        batch.release_camera()
        assert batch.observe()[0]["tick"]==0
        print("PARALLEL_CAMERA_OK",batch.device,len(order),moved["depth"].shape)
    finally:
        w.close()
        batch.release_camera()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",nargs="?",type=Path)
    args=parser.parse_args()
    run(False,args.directory)
    run(True,args.directory)
