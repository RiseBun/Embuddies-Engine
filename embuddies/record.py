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
           shading="sensor", workers=1, shadow_samples=1, surfaces=None):
    """Record the post-action observation after each control interval."""
    if not isinstance(stride, int) or not 1 <= stride <= 10000:
        raise ValueError("stride must be in 1..10000")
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
            world.attach_visuals(surfaces)
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as f:
            tmp = Path(f.name)
        with h5py.File(tmp, "w") as h:
            h.attrs.update(schema="embuddies.native.v2" if surfaces else "embuddies.native.v1",dt=world.timestep,stride=stride,
                           scene_sha256=hashlib.sha256(raw).hexdigest(),
                           labels=json.dumps(world.labels),joints=json.dumps(world.joints),
                           free_bodies=json.dumps(world.free_bodies),alignment="post_action",
                           shading=shading,shadow_samples=shadow_samples,renderer="emb-camera-v2")
            h.create_dataset("scene_json", data=np.frombuffer(raw,"u1"))
            if surfaces:
                group=h.create_group("visuals")
                for index,s in enumerate(surfaces):
                    mesh=group.create_dataset(str(index),data=np.frombuffer(s["data"],"u1"),
                                              compression="lzf")
                    mesh.attrs["surface"]=json.dumps({k:v for k,v in s.items() if k!="data"})
                    mesh.attrs["sha256"]=hashlib.sha256(s["data"]).hexdigest()
            total = 0
            commands=((a,None) for a in actions) if efforts is None else zip(actions,efforts,strict=True)
            if efforts is not None:
                h.attrs.update(drive="position_plus_effort",effort_units="N for slides, Nm for hinges")
            for i,(u,effort) in enumerate(commands):
                for _ in range(stride):
                    obs = world.step(u,effort=effort)
                frame = world.render(width,height,shading=shading,workers=workers,
                                     shadow_samples=shadow_samples,visual=bool(surfaces))
                if frame["tick"] != obs.tick:
                    raise RuntimeError("sensor tick mismatch")
                if i == 0:
                    h.attrs["camera_labels"]=json.dumps(frame["camera_labels"])
                    for key in ("intrinsics","origin","axes"):
                        h.attrs[key] = frame[key]
                force = np.zeros((len(world.labels),3))
                for c in world.contacts():
                    force[world.labels.index(c["a"])] -= c["force"]
                    force[world.labels.index(c["b"])] += c["force"]
                row = dict(action=np.asarray(u,dtype=float),qpos=np.asarray(obs.qpos),
                           qvel=np.asarray(obs.qvel),time=np.asarray(obs.time),
                           contact_force=force, tick=np.asarray(obs.tick))
                if efforts is not None:
                    row["effort"]=np.asarray(effort,dtype=float)
                row.update({k:frame[k] for k in ("rgb","depth","part_id","normal")})
                for key, a in row.items():
                    if not i:
                        h.create_dataset(key, shape=(0,*a.shape),
                                         maxshape=(None,*(n or None for n in a.shape)),
                                         dtype=a.dtype, compression="lzf" if a.ndim>=2 else None)
                    h[key].resize(i+1,axis=0)
                    if a.size:
                        h[key][i] = a
                total += 1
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
