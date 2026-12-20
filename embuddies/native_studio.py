"""Native scene compilation and immutable timeline views for Studio."""
from copy import deepcopy
from pathlib import Path
import io
import json

import numpy as np
from PIL import Image
from ._native import frame_quat

from . import World
from .dynamics import body_properties, RECIPES, local_mesh


def bake(scene):
    from ._native import primitive, scene_transaction, solid_mesh, sweep

    doc = json.loads(scene_transaction(json.dumps(scene,allow_nan=False),"{}")[0])
    for body in doc["bodies"]:
        for i, part in enumerate(body["parts"]):
            kind = part["kind"]
            if kind in RECIPES:
                vertices, faces = local_mesh(part)
            elif kind == "mesh":
                mesh = (part["vertices"],part["faces"])
            elif kind == "sweep":
                mesh = sweep(part["profile"],part["path"])
            else:
                if kind == "box":
                    size = part["size"]
                else:
                    diameter = 2 * part["radius"]
                    size = [diameter,diameter,part.get("height",diameter)]
                mesh = primitive(kind,size)
            if kind not in RECIPES:
                scale = np.broadcast_to(part.get("scale",1.),(3,)).tolist()
                vertices, faces = solid_mesh(mesh,scale,part.get("quat",[1,0,0,0]),part.get("pos",[0,0,0]))
            body["parts"][i] = dict(kind="mesh",id=part["id"],vertices=vertices,faces=faces,
                                    finish=part.get("finish","auto"),rgba=part.get("rgba",[0.35,0.55,0.8,1]),
                                    density=part.get("density",600.),friction=part.get("friction",0.7))
    return doc



def compile_native(scene, folder):
    """Keep authored geometry intact and store the effective contact model beside it."""
    if scene.get("robot") == "panda":
        raise ValueError("Panda requires the reference backend")
    visual = bake(scene)
    physics = deepcopy(scene)
    proxies = {}
    for b, vb in zip(physics["bodies"], visual["bodies"], strict=True):
        for part, mesh in zip(b["parts"], vb["parts"], strict=True):
            if part["kind"] == "cylinder":
                proxies[part["id"]] = ("cylinder_box" if physics.get("cylinder_proxy")=="box"
                                       else "cylinder_48")
            elif part["kind"] in ("mesh", "sweep", *RECIPES):
                part.clear()
                part.update(deepcopy(mesh))
                proxies[part["id"]] = "convex_cells"
    physics["collision_proxies"] = proxies
    model = NativeScene(physics,scene)
    if model.world._native.initial_penetration() > 0.002:
        model.world.close()
        raise ValueError("初始碰撞穿透超过 2 mm，未修改当前版本")
    if folder is None:
        return model
    for name, data in (("scene",scene),("baked",visual),("physics",physics)):
        Path(folder,name+".json").write_bytes(json.dumps(data, allow_nan=False).encode())
    return model


def arm_surfaces(scene):
    """Only resolve a configured local arm, never an asset path from a submitted scene."""
    import os
    xml = os.getenv("EMB_PANDA_XML")
    if not xml or not scene.get("joint_map"):
        return []
    from .arm_import import import_arm
    surfaces = []
    original = import_arm(xml, visuals=surfaces)
    if original["joint_map"] != scene["joint_map"]:
        return []
    # A changed part must stay visible instead of being masked by the factory skin.
    by_name = {b["id"]: b for b in scene["bodies"]}
    allowed = set()
    for b in original["bodies"]:
        actual = by_name.get(b["id"])
        if not actual or actual.get("parent") != b.get("parent"):
            continue
        if not b.get("joint") and actual.get("pos", [0,0,0]) != b.get("pos", [0,0,0]):
            continue
        if len(actual["parts"]) != len(b["parts"]):
            continue
        def same(x,y):
            attrs = ("rgba","pos","quat","scale","size","vertices","faces")
            return (x["id"] == y["id"] and x["kind"] == y["kind"]
                    and x.get("finish","auto") == y.get("finish","auto")
                    and all(np.array_equal(x.get(k),y.get(k)) for k in attrs))
        if all(same(x,y) for x,y in zip(actual["parts"],b["parts"])):
            allowed.add(b["id"])
    return [s for s in surfaces if s["body"] in allowed]


class NativeScene:
    def __init__(self, scene, authored=None):
        self.authored = authored if authored is not None else scene
        self.scene = scene
        self.world = World.load(scene)
        self._skin = True if self.world._visual is not None else None
        self.dt = self.world.timestep
        self.nu = len(self.world.joints)
        self.mass_properties = {}
        for body in scene["bodies"]:
            mass, center, tensor = body_properties(body)
            self.mass_properties[body["id"]] = dict(
                mass_kg=float(mass), center_m=center, inertia_kg_m2=tensor,
                source="explicit" if "inertial" in body else "geometry")
        self.mass = {key: value["mass_kg"] for key,value in self.mass_properties.items()}
        drives = {b["id"]:b.get("joint",{}) for b in scene["bodies"]}
        self.limits = np.array([drives[k]["range"] for k in self.world.joints],float).reshape(-1,2)
        self.indices = np.arange(self.nu)
        self.proxies = scene.get("collision_proxies",{})

    def poses(self, row):
        view = self.world.replay_view(row["q"]) if row else self.world
        try:
            q = view.observe().qpos
            transforms = {}
            for name,(pos,axes) in zip(view.joints,view._native.link_frames(),strict=True):
                transforms[name] = [*pos,*frame_quat(axes)]
            for i,name in enumerate(view.free_bodies):
                offset = self.nu + i*7
                transforms[name] = q[offset:offset+7]
            rows = []
            for body in self.scene["bodies"]:
                name = body["id"]
                if name not in transforms:
                    parent = transforms.get(body.get("parent"),[0,0,0])
                    pos = np.asarray(parent[:3])+body.get("pos",[0,0,0])
                    transforms[name] = [*pos.tolist(),1,0,0,0]
                rows.append(transforms[name])
            return rows
        finally:
            if row:
                view.close()

    def camera(self, params, studio, pixel=None):
        from ._native import orbit_camera
        size, origin, axes, intrinsics = orbit_camera(params,pixel)
        if studio and self._skin is None:
            surfaces = arm_surfaces(self.authored)
            if surfaces:
                self.world.attach_visuals(surfaces)
            self._skin = bool(surfaces)
        return dict(width=size[0],height=size[1],origin=origin,axes=axes,
                    intrinsics=intrinsics,visual=bool(studio and self._skin))

    def pick(self,row,params,start,end,mode,snap,studio):
        from ._native import orbit_drag
        opts=self.camera(params,studio,start)
        view=self.world.replay_view(row["q"]) if row else self.world
        try:
            pixel=view.render(**opts)
            slot=int(pixel["part_id"][0,0])
            if not slot:
                return dict(hit=False)
            body,part=pixel["camera_labels"][slot-1]
            depth=float(pixel["depth"][0,0])
            point,delta=orbit_drag(params,start,end,depth,mode,snap)
            return dict(hit=True,body=body,part=part,depth=depth,point=point,
                        normal=pixel["normal"][0,0].tolist(),delta=delta)
        finally:
            if row:
                view.close()

    def frame(self, row, az, el, dist, ratio, studio=False, gpu=False, quality=False):
        opts=self.camera([az,el,dist,ratio],studio)
        view = self.world.replay_view(row["q"]) if row else self.world
        try:
            rgb = view.render(**opts,shading="studio" if studio else "sensor",
                              workers=6,shadow_samples=16 if studio and quality else 4,
                              cuda_device=0 if gpu else None)["rgb"]
            out = io.BytesIO()
            Image.fromarray(rgb).save(out,"JPEG",quality=90)
            return out.getvalue()
        finally:
            if row:
                view.close()


def export_trace(folder, trace, output, gpu=False, quality=False):
    """Replay held controls and reject any export inconsistent with the timeline."""
    import h5py
    from .record import record
    frames = trace["frames"][1:]
    if not frames or any(not row.get("action") or row["tick"] != 10*(i+1)
                         for i,row in enumerate(frames)):
        raise ValueError("请先重新执行当前场景，生成完整动作序列")
    efforts=[r["effort"] for r in frames] if "effort" in frames[0] else None
    record(folder/"physics.json", [r["action"] for r in frames], output, stride=10,efforts=efforts,
           shading="studio",workers=4,shadow_samples=16 if quality else 4,cuda_device=0 if gpu else None,
           surfaces=arm_surfaces(json.loads((folder/"scene.json").read_bytes())))
    with h5py.File(output,"r+") as h:
        for name,field in [("qpos","q"),("qvel","v")]:
            if not np.allclose(h[name][:],[r[field] for r in frames],atol=1e-10,rtol=0):
                raise ValueError("状态重放不一致，已取消导出")
        if trace.get("estimate") is not None:
            from .tabletop import locate
            scene=json.loads((folder/"physics.json").read_bytes())
            cfg=scene["pick"]
            world=World.load(scene)
            try:
                frame=world.render(**cfg["sensor"])
            finally:
                world.close()
            goal,_,pixels=locate(frame,cfg["bounds"])
            if pixels!=trace["pixels"] or not np.allclose(goal,trace["estimate"],rtol=0,atol=1e-9):
                raise ValueError("深度定位重放不一致")
            g=h.create_group("pick")
            g.attrs.update(goal=goal,sensor_tick=0,status=trace["status"])
            for key in ("depth","origin","axes","intrinsics"):
                g.create_dataset(key,data=frame[key])
            g.attrs["physics"]=trace.get("physics","emb-dynamics")
            g.attrs["grip_mode"]=trace.get("grip_mode","position")
            for key in ("pad_n","lift_m","bilateral","normal_n","shear_n","shift"):
                if key not in frames[0]:
                    continue
                g.create_dataset(key,data=[row[key] for row in frames])
            g.create_dataset("stage",data=np.asarray([r["stage"] for r in frames],dtype="S16"))
        h.attrs.update(revision=folder.name,controller=trace["mode"],
                       success=bool(trace["success"]),replay_verified=True)
        h.create_dataset("authored_json",data=np.frombuffer((folder/"scene.json").read_bytes(),"u1"))
        h.create_dataset("trace_json",data=np.frombuffer(json.dumps(trace).encode(),"u1"))
