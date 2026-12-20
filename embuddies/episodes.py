"""Stream verified native episodes into HDF5 without running physics or a policy."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np


def _check(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"corrupted episode file: {path}")


def _episode(group, root, index, run, checksum):
    cfg = run["config"]
    folder = root / f"episode-{index:06d}"
    path = folder / "episode.json"
    _check(path, checksum)
    entry = json.loads(path.read_bytes())
    if entry["run"] != run["key"] or entry["index"] != index:
        raise ValueError("episode identity mismatch")
    streams = {"rgb": ("rgb.u8","u1",3), "depth": ("depth.f32","<f4",1),
               "part_id": ("part.u16","<u2",1), "normal": ("normal.f32","<f4",3)}
    required = ["scene.json", "states.jsonl"]
    if cfg["frames"]:
        required.extend(["camera.json", *(info[0] for info in streams.values())])
    for name in required:
        _check(folder/name, entry["files"][name])
    raw = (folder/"scene.json").read_bytes()
    group["scene.json"] = raw
    bodies = [b["id"] for b in json.loads(raw)["bodies"]]
    count = entry["steps"]
    mode = cfg["controller"]["type"]
    scored = mode != "replay"
    obs = group.create_group("observations")
    with (folder/"states.jsonl").open("rb") as source:
        first = json.loads(next(source))
        slots = first["parts"]
        owners = [bodies.index(owner) for owner,_ in slots]
        stride = first["stride"]
        group.attrs.update(seed=cfg["seed"], world_index=index, attempt=entry["attempt"],
                           num_samples=count, outcome=entry["outcome"], planner=cfg["controller"].get("planner",mode),
                           interval_parts=json.dumps(slots), interval_steps=stride,
                           impulse_units="N s", bodies=json.dumps(bodies),
                           joints=json.dumps(first["joints"]), free_bodies=json.dumps(first["free_bodies"]))
        if scored:
            group.attrs.update(success=entry["outcome"]=="terminated", task_runtime="rust.position.v1")
        if mode=="shooting":
            group.attrs.update(planner="rust.shooting.v1",lookahead=cfg["controller"]["lookahead"])
        def put(dst,key,value,i,n):
            arr = np.asarray(value)
            if arr.dtype.kind not in "biuf" or not np.isfinite(arr).all():
                raise ValueError(f"invalid {key} at step {i}")
            if i == 0:
                dst.create_dataset(key,shape=(n,*arr.shape),dtype=arr.dtype)
            dst[key][i] = arr
        def observation(i,row):
            if row["tick"] != i*stride:
                raise ValueError("misaligned simulation ticks")
            for key in ("qpos","qvel","time","tick"):
                put(obs,key,row[key],i,count+1)
            forces = np.zeros((len(bodies),3))
            if i:
                np.add.at(forces,owners,row["part_force"])
            put(obs,"contact_force",forces,i,count+1)
            put(obs,"ncon",row.get("ncon",0),i,count+1)
            for key,default in (("part_force",np.zeros((len(slots),3))),
                                ("part_impulse",np.zeros((len(slots),3))),
                                ("part_steps",np.zeros(len(slots),int)),
                                ("part_first",np.full(len(slots),-1))):
                put(obs,key,row.get(key,default),i,count+1)
        observation(0,first)
        for i in range(count):
            row = json.loads(next(source))
            observation(i+1,row)
            put(group,"actions",row["action"],i,count)
            if cfg["controller"].get("servo"):
                put(group,"nominal_actions",row["nominal_action"],i,count)
                put(group,"feedback",row["feedback"],i,count)
            if scored:
                for name,key in [("rewards","reward"),("terminated","terminated"),("truncated","truncated")]:
                    put(group,name,row[key],i,count)
            if mode=="shooting":
                for key in ("index","returns","success"):
                    put(group,"proposal_"+key,row["proposal"][key],i,count)
        if source.read(1):
            raise ValueError("unexpected extra observation")
    if cfg["frames"]:
        meta = json.loads((folder/"camera.json").read_bytes())
        if meta["frames"] != count+1:
            raise ValueError("wrong number of camera frames")
        camera = group.create_group("camera")
        for key in ("intrinsics","origin","axes"):
            camera.attrs[key] = meta[key]
        camera.attrs.update(labels=json.dumps(meta.get("camera_labels",slots)),
                            visual=cfg["visual"],studio=cfg["studio"])
        for key,(filename,dtype,channels) in streams.items():
            dims = (meta["height"],meta["width"]) + ((channels,) if channels>1 else ())
            dest = obs.create_dataset(key,shape=(count+1,*dims),dtype=dtype,
                                      chunks=(1,*dims),compression="lzf")
            with (folder/filename).open("rb") as src:
                for i in range(count+1):
                    dest[i] = np.fromfile(src,dtype=dtype,count=int(np.prod(dims))).reshape(dims)
                if src.read(1):
                    raise ValueError("extra image data")


def pack(root, output):
    root, output = Path(root), Path(output)
    run = json.loads((root/"run.json").read_bytes())
    done = json.loads((root/"complete.json").read_bytes())
    _check(root/"run.json",done["run_sha256"])
    cfg = run["config"]
    hashes = done["episode_sha256"]
    if (cfg["schema"]!="emb.generate.v1" or run["key"]!=done["key"]
            or len(hashes)!=cfg["episodes"]):
        raise ValueError("incomplete run")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as f:
        tmp = Path(f.name)
    try:
        with h5py.File(tmp,"w") as h:
            schema = ("embuddies.replays.v1" if cfg["controller"]["type"]=="replay"
                      else "embuddies.transitions.v1")
            h.attrs.update(schema=schema,backend="rust",world_count=len(hashes),
                           run=json.dumps(run))
            demos = h.create_group("data")
            for i,checksum in enumerate(hashes):
                _episode(demos.create_group(f"demo_{i}"),root,i,run,checksum)
        os.link(tmp,output)
    finally:
        tmp.unlink(missing_ok=True)
