"""Collect three synchronized cameras and compare native CLI, PyO3 CPU and CUDA."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from embuddies import World


def audit(binary, out, cuda):
    out.mkdir()
    examples = Path(__file__).resolve().parents[1] / "examples"
    env = dict(os.environ, EMB_PYTHON=str(out / "absent"))

    def cli(*args):
        return subprocess.check_output([binary, *args], env=env, cwd=out)

    cli("urdf", examples / "inspection-visual.urdf", "robot.json")
    doc = json.loads((out / "robot.json").read_text())
    target = np.array([-.035, .135, .103])
    origin = np.array([.394, -.203, .389])
    look = target - origin
    look /= np.linalg.norm(look)
    right = np.cross(look,[0,0,1])
    right /= np.linalg.norm(right)
    doc["camera"] = origin.tolist()
    doc["axes"] = np.r_[right,np.cross(right,look)].tolist()
    doc["bodies"].append(dict(id="ground",pos=[0.,0.,-.011],parts=[
        dict(id="table",kind="box",size=[3.,3.,.02],rgba=[.235,.257,.295,1],finish="satin")]))
    (out / "scene.json").write_text(json.dumps(doc))
    cli("edit", "scene.json", examples / "appearance.json", "edited.json")
    commands = [[-.38,.025]]*6 + [[.45,.085]]*10 + [[-.12,.015]]*6
    (out / "actions.json").write_text(json.dumps(commands))
    baseline = None
    peak = {}
    images = {}
    for name, source, flags in [("contact","scene.json",[]),("visual","scene.json",["--visual"]),
                                 ("edited","edited.json",["--visual"])]:
        trace = cli("simulate",source,"actions.json","--stride","20","--frames",name,
                    "--studio",*flags)
        if baseline is None:
            baseline = trace
        assert baseline == trace == (out/name/"states.jsonl").read_bytes()
        frames = [json.loads(x) for x in trace.splitlines()]
        info = json.loads((out/name/"camera.json").read_text())
        assert info["frames"] == len(commands)+1
        labels = info.get("camera_labels",frames[0]["parts"])
        world = World.load(out/source)
        try:
            opts = dict(shading="studio",visual=bool(flags),shadow_samples=4,workers=4)
            for k in (0, 6, 16, 22):
                view = world.replay_view(frames[k]["qpos"])
                try:
                    cpu = view.render(160,120,**opts)
                    assert [list(x) for x in cpu["camera_labels"]] == labels
                    for key, stream in [("rgb","rgb.u8"),("depth","depth.f32"),
                                        ("normal","normal.f32"),("part_id","part.u16")]:
                        payload = cpu[key].tobytes()
                        with (out/name/stream).open("rb") as f:
                            f.seek(k*len(payload))
                            assert payload == f.read(len(payload)), (name,k,key)
                    if cuda:
                        gpu = view.render(160,120,cuda_device=0,**opts)
                        for key in ("rgb","part_id","normal","depth"):
                            error = float(abs(cpu[key].astype(float)-gpu[key]).max())
                            peak[key] = max(peak.get(key,0),error)
                            assert error <= (1 if key=="rgb" else 0), (name,k,key,error)
                    if k == 16:
                        image = view.render(800,600,**opts)
                        Image.fromarray(image["rgb"]).save(out/(name+".png"))
                        images[name] = image
                finally:
                    view.close()
        finally:
            world.close()
    for a,b in [("contact","visual"),("visual","edited")]:
        assert np.any(images[a]["rgb"] != images[b]["rgb"])
        assert np.any(images[a]["depth"] != images[b]["depth"])
    result = dict(ticks=frames[-1]["tick"],frames=len(frames),camera_checks=12,
                  peak_cuda=peak,labels={k:len(v["camera_labels"]) for k,v in images.items()})
    from embuddies.record import record
    import h5py
    record(out/"edited.json", commands, out/"visual.h5", stride=20, shading="studio",
           workers=4, shadow_samples=4, cuda_device=0 if cuda else None, batch_size=8)
    record(out/"edited.json", commands, out/"proxy.h5", stride=20, visual=False)
    with h5py.File(out/"visual.h5") as full, h5py.File(out/"proxy.h5") as proxy:
        assert full.attrs["visual_source"] == "scene_json"
        assert proxy.attrs["visual_source"] == "collision"
        for field in ("tick","qpos","qvel","action","contact_force","part_impulse"):
            np.testing.assert_array_equal(full[field][:], proxy[field][:])
        assert len(json.loads(full.attrs["camera_labels"])) == len(labels)
        assert full["contact_force"].shape == (len(commands),5,3)
        for field, filename in [("part_id","part.u16"),("depth","depth.f32"),
                                ("normal","normal.f32"),("rgb","rgb.u8")]:
            from_cli = np.fromfile(out/"edited"/filename,dtype=full[field].dtype)
            post = from_cli.reshape(-1,*full[field].shape[1:])[1:]
            if cuda and field == "rgb":
                # Follow the CUDA camera oracle's one-level tolerance for 8-bit shading.
                diff = abs(post.astype(np.int16) - full[field][:])
                result["cuda_rgb_delta"] = dict(maximum=int(diff.max()),
                                               changed=int(np.count_nonzero(diff)),
                                               total=diff.size)
                assert diff.max() <= 1
            else:
                np.testing.assert_array_equal(post, full[field][:])
        result["dataset_frames"] = len(full["tick"])
        assert result["dataset_frames"] == len(commands)
    (out/"audit.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--cuda",action="store_true")
    args=parser.parse_args()
    audit(args.binary.resolve(),args.out.resolve(),args.cuda)
