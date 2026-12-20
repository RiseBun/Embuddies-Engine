"""Stream aligned physics and camera frames to a portable HDF5 trajectory."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from . import World


def record(scene, actions, out, *, stride=1, width=160, height=120, efforts=None,
           shading="sensor", workers=1, shadow_samples=1, surfaces=None, cuda_device=None, batch_size=16, visual=None):
    """Record the post-action observation after each control interval."""
    if not isinstance(stride, int) or not 1 <= stride <= 10000:
        raise ValueError("stride must be in 1..10000")
    if type(batch_size) is not int or not 1<=batch_size<=256:
        raise ValueError("batch_size must be in 1..256")
    if not isinstance(scene, dict) and Path(scene).suffix.lower() == ".urdf":
        from .arm_import import import_arm
        scene = import_arm(scene)
    raw = Path(scene).read_bytes() if not isinstance(scene, dict) else json.dumps(
        scene, sort_keys=True, allow_nan=False
    ).encode()
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    world = World.load(json.loads(raw))
    tmp = None
    try:
        if surfaces:
            if visual is False:
                raise ValueError("explicit surfaces conflict with collision view")
            world.attach_visuals(surfaces)
        if visual is None:
            visual = world._visual is not None
        if visual and world._visual is None:
            raise ValueError("scene has no visual surfaces")
        schema = ("embuddies.native.v2" if surfaces else
                  "embuddies.native.v3" if visual else "embuddies.native.v1")
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as f:
            tmp = Path(f.name)
        with h5py.File(tmp, "w") as h:
            h.attrs.update(schema=schema,visual_source="external" if surfaces else "scene_json" if visual else "collision",dt=world.timestep,stride=stride,
                           scene_sha256=hashlib.sha256(raw).hexdigest(),
                           labels=json.dumps(world.labels),joints=json.dumps(world.joints),
                           free_bodies=json.dumps(world.free_bodies),alignment="post_action",
                           shading=shading,shadow_samples=shadow_samples,renderer="emb-camera-v3")
            h.create_dataset("scene_json", data=np.frombuffer(raw,"u1"))
            if surfaces:
                group=h.create_group("visuals")
                for index,s in enumerate(surfaces):
                    mesh=group.create_dataset(str(index),data=np.frombuffer(s["data"],"u1"),
                                              compression="lzf")
                    mesh.attrs["surface"]=json.dumps({k:v for k,v in s.items() if k!="data"})
                    mesh.attrs["sha256"]=hashlib.sha256(s["data"]).hexdigest()
            h.attrs.update(interval_parts=json.dumps(world.labels), impulse_units="N s",
                           interval_steps=stride)
            total = 0
            commands=((a,None) for a in actions) if efforts is None else zip(actions,efforts,strict=True)
            if efforts is not None:
                h.attrs.update(drive="position_plus_effort",effort_units="N for slides, Nm for hinges")
            planes = ("rgb","depth","part_id","normal")
            camera = dict(shading=shading,workers=workers,shadow_samples=shadow_samples,
                          visual=visual,cuda_device=cuda_device)
            batch = 1 if cuda_device is None else min(batch_size,4194304//max(1,width*height))
            if batch < 1:
                raise ValueError("camera pixel budget exceeded")
            h.attrs["camera_device"] = "cpu" if cuda_device is None else f"cuda:{cuda_device}"
            h.attrs["camera_batch_size"] = batch
            pending = []

            def flush(start):
                poses = [row["qpos"] for row in pending] if cuda_device is not None else None
                frame = world.render(width,height,poses=poses,**camera)
                if poses is None and frame["tick"] != pending[0]["tick"]:
                    raise RuntimeError("sensor tick mismatch")
                if not start:
                    h.attrs["camera_labels"]=json.dumps(frame["camera_labels"])
                    for key in ("intrinsics","origin","axes"):
                        h.attrs[key] = frame[key]
                for j,row in enumerate(pending):
                    i = start+j
                    row.update({k:frame[k] if poses is None else frame[k][j] for k in planes})
                    for key, a in row.items():
                        if not i:
                            h.create_dataset(key, shape=(0,*a.shape),
                                             maxshape=(None,*(n or None for n in a.shape)),
                                             dtype=a.dtype, compression="lzf" if a.ndim>=2 else None)
                        h[key].resize(i+1,axis=0)
                        if a.size:
                            h[key][i] = a
                pending.clear()

            for u,effort in commands:
                interval = world.control_interval(u, stride, effort=effort)
                obs = interval.end
                force = np.zeros((len(world.labels),3))
                for c in world.contacts():
                    force[world.labels.index(c["a"])] -= c["force"]
                    force[world.labels.index(c["b"])] += c["force"]
                # Copy mutable commands before advancing a streaming controller.
                row = dict(action=np.array(u,dtype=float),qpos=np.asarray(obs.qpos),
                           qvel=np.asarray(obs.qvel),time=np.asarray(obs.time),
                           contact_force=force,tick=np.asarray(obs.tick))
                if efforts is not None:
                    row["effort"]=np.array(effort,dtype=float)
                row.update(interval.arrays())
                pending.append(row)
                total += 1
                if len(pending)==batch:
                    flush(total-len(pending))
            if pending:
                flush(total-len(pending))
            if cuda_device is not None and total:
                h.attrs["camera_gpu"] = json.dumps(world.camera_stats(cuda_device))
            if not total:
                raise ValueError("no frames")
            h.attrs["frames"] = total
        # Same-directory hard link publishes a complete file without overwriting a run.
        os.link(tmp,out)
        return total
    finally:
        world.close()
        if tmp:
            tmp.unlink(missing_ok=True)
