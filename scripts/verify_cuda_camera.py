"""Installed-wheel camera audit. CPU oracle and CUDA use the same tick and calibration."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
import tempfile

import h5py
import numpy as np
from PIL import Image

from embuddies import World, _native
from embuddies.arm_import import import_arm
from embuddies.record import record
from embuddies.tabletop import tabletop


def compare(cpu, gpu, peak):
    for name in ["normal", "depth", "part_id", "rgb"]:
        diff = np.abs(cpu[name].astype(np.float64) - gpu[name])
        peak[name] = max(peak.get(name, 0), float(diff.max()))
        if name == "rgb":
            assert diff.max() <= 1, (name, peak)
        else:
            np.testing.assert_array_equal(cpu[name], gpu[name])


def timed(w, opts):
    start = perf_counter()
    image = w.render(**opts)
    return perf_counter() - start, image


def audit(out):
    assert _native.HAS_CUDA_KERNEL
    surfaces = []
    scene = tabletop(import_arm(os.environ["EMB_PANDA_XML"], visuals=surfaces),
                     kind="cylinder", size=.074)
    scene["bodies"].append(dict(id="ground", pos=[0,0,-.027],
        parts=[dict(id="floor",kind="box",size=[3.4,3.4,.05],rgba=[.24,.27,.3,1])]))
    for body in scene["bodies"][-3:]:
        for part in body["parts"]:
            part["finish"] = dict(floor="polymer",surface="satin").get(part["id"],"coat")
    origin = np.array([1.12,-1.18,.96])
    forward = np.array([.21,0,.39]) - origin
    forward /= np.linalg.norm(forward)
    right = np.cross(forward,[0,0,1])
    right /= np.linalg.norm(right)
    opts = dict(width=640,height=440,origin=origin,axes=[right,np.cross(forward,right),forward],
                intrinsics=[735,735,319.5,219.5],shading="studio",shadow_samples=4,
                workers=6,visual=True)
    w = World.load(scene)
    peak = {}
    report = dict(peak_error=peak, meshes=len(surfaces))
    out.mkdir(exist_ok=True,parents=True)
    try:
        w.attach_visuals(surfaces)
        gpu = dict(opts,cuda_device=0)
        report["first_gpu_s"], image = timed(w,gpu)
        Image.fromarray(image["rgb"]).save(out/"cuda.png")
        cpu_frame = w.render(**opts)
        Image.fromarray(cpu_frame["rgb"]).save(out/"cpu.png")
        compare(cpu_frame,image,peak)
        for key, config in [("cpu6_s",opts),("gpu_s",gpu)]:
            report[key] = median(timed(w,config)[0] for _ in range(5))
        saved = w.observe()
        poses = []
        for delta in np.linspace(-.38,.38,12):
            row = list(saved.qpos)
            row[0] += delta
            row[-7] += delta * .06
            poses.append(row)
        small = dict(opts,width=161,height=111,intrinsics=[184,184,80,55])
        for visual in [True,False]:
            for mode in ["sensor","studio"]:
                cfg = dict(small,visual=visual,shading=mode)
                batch = w.render(**cfg,cuda_device=0,poses=poses)
                assert batch["tick"] is None
                assert np.any(batch["part_id"][0]!=batch["part_id"][-1])
                for i,row in enumerate(poses):
                    view = w.replay_view(row)
                    try:
                        reference = view.render(**cfg)
                        compare(reference,{k:batch[k][i] for k in peak},peak)
                    finally:
                        view.close()
        report["batch_frames"] = len(poses)*4
        assert w.observe().qpos == saved.qpos and w.observe().tick == saved.tick
        report["cache"] = w.camera_stats()
        assert report["cache"]["uploads"] == 1
        for rows in ([poses[0][:-1]], [poses[0]]*257, [[np.nan]+poses[0][1:]]):
            try:
                w.render(**small,cuda_device=0,poses=rows)
            except ValueError:
                pass
            else:
                raise AssertionError("accepted invalid poses")
        # Force a new immutable acceleration structure even for identical input.
        w.attach_visuals(surfaces)
        compare(w.render(**small),w.render(**small,cuda_device=0),peak)
        assert w.camera_stats()["uploads"] == 2
    finally:
        w.close()
    with tempfile.TemporaryDirectory() as tmp:
        goal = scene["task"]["goal"]
        actions = [[goal[0]+i*.025]+goal[1:] for i in range(19)]
        for mode, ordinal in [("cpu",None),("gpu",0)]:
            record(scene, actions, Path(tmp)/(mode+".h5"), stride=10, width=161,height=111,
                   workers=6, shading="studio",shadow_samples=4,surfaces=surfaces,
                   cuda_device=ordinal,batch_size=8)
        with h5py.File(Path(tmp)/"cpu.h5") as a,h5py.File(Path(tmp)/"gpu.h5") as b:
            assert b.attrs["camera_batch_size"]==8
            assert json.loads(b.attrs["camera_gpu"])["uploads"]==1
            for k in ("tick","action","contact_force","qpos","qvel"):
                np.testing.assert_array_equal(a[k][:],b[k][:])
            compare({k:a[k][:] for k in peak},{k:b[k][:] for k in peak},peak)
            assert np.any(b["part_id"][0]!=b["part_id"][-1])
            report["hdf5_frames"] = len(b["tick"])
    report["speedup"] = report["cpu6_s"]/report["gpu_s"]
    (out/"audit.json").write_text(json.dumps(report,indent=2))
    print("CUDA_CAMERA_OK", report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    audit(parser.parse_args().directory)
