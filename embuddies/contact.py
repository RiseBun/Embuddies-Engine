"""Rigid contact simulation for Engine JSON. No MuJoCo import or MJCF conversion."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np

from ._native import ContactBatch, convex_cells
from .dynamics import mechanism, body_properties, IndependentReach, local_mesh, RECIPES


def convex_geometry(part):
    """Triangulate the convex envelope once during scene preparation."""
    from ._native import convex_hull
    vertices,_=local_mesh(part)
    return convex_hull(vertices)


def compile_contact(scene):
    scene = deepcopy(scene)
    drives = [b["id"] for b in scene["bodies"] if b.get("joint",{}).get("type") in ("slide","hinge")]
    origins = {None: np.zeros(3)}
    robot = []
    names = []
    colliders = []
    labels = []
    seen = set()
    for body in scene["bodies"]:
        key = body["id"]
        if not key or key in seen:
            raise ValueError("duplicate or empty body name")
        seen.add(key)
        parent = body.get("parent")
        kind = body.get("joint", {}).get("type", "fixed")
        pos = np.array(body.get("pos", [0]*3), dtype=float)
        quat = body.get("quat", [1,0,0,0])
        link = None
        if kind in ("slide", "hinge"):
            if parent in origins:
                body["pos"] = (pos + origins[parent]).tolist()
                body["parent"] = None
            elif parent not in names:
                raise ValueError("expected fixed or driven parent")
            link = len(names)
            names.append(key)
            robot.append(body)
        elif kind == "fixed" and parent in origins and quat == [1,0,0,0]:
            origins[key] = pos + origins[parent]
        elif kind != "free" or parent is not None:
            raise ValueError("unsupported fixed frame or nested free body")
        owner = len(colliders)
        if kind == "free":
            if not body["parts"] or body.get("gravcomp",0):
                raise ValueError("expected free body with parts and no gravity compensation")
            total, center, tensor = body_properties(body)
        for part in body["parts"]:
            shape = part["kind"]
            cells = [None]
            offset = np.array(part.get("pos", [0]*3), dtype=float)
            rot = part.get("quat", [1,0,0,0])
            if shape in ("mesh","sweep",*RECIPES):
                proxy = scene.get("collision_proxies",{}).get(part["id"],"convex_cells")
                if proxy == "convex_hull":
                    cells = [convex_geometry(part)]
                elif proxy == "convex_cells":
                    cells = convex_cells(local_mesh(part))
                else:
                    raise ValueError("unknown mesh contact model")
                offset,rot = np.zeros(3),[1,0,0,0]
                shape = "mesh"
            else:
                scale = float(part.get("scale",1))
                if not scale > 0:
                    raise ValueError("invalid scale")
                if shape == "box":
                    half = np.asarray(part["size"])*0.5
                elif shape == "sphere":
                    half = np.full(3,part["radius"])
                elif shape == "cylinder":
                    half = np.array([part["radius"],part["radius"],0.5*part["height"]])
                    if scene.get("cylinder_proxy") == "box":
                        shape = "box"
                else:
                    raise ValueError("unsupported collider")
                half = half * scale
            if kind == "fixed":
                offset += origins[key]
            for geometry in cells:
                if geometry is not None:
                    half = np.max(np.abs(geometry[0]),axis=0)
                mass, inertial = 0., None
                p, q = offset.tolist(), rot
                v, w = body.get("velocity",[0]*3), body.get("omega",[0]*3)
                mount = (len(colliders),len(labels),[0]*3,[1,0,0,0])
                if kind == "free":
                    mount = (owner,len(labels),p,q)
                    if len(colliders) == owner:
                        mass, p, q = total, pos.tolist(), quat
                        inertial = (center,tensor)
                    else:
                        p,q,v,w = [0]*3,[1,0,0,0],[0]*3,[0]*3
                excluded = drives.index(body["exclude_link"]) if "exclude_link" in body else None
                mount = (*mount,excluded)
                colliders.append((link,shape,half.tolist(),mass,
                                  part.get("friction",0.7),p,q,v,w,
                                  geometry,inertial,mount))
            label = (key, part["id"])
            if label in labels:
                raise ValueError("duplicate collider name")
            labels.append(label)
    dt = scene.get("dt",0.002)
    links = mechanism(dict(bodies=robot))[1][1] if robot else []
    params = scene.get("contact_response")
    compliance = [0.,0.]
    keys = {"time_constant", "damping_ratio"}
    pyramid = (isinstance(params, dict) and params.get("cone") == "pyramid"
               and set(params) == keys | {"cone"})
    if pyramid or (isinstance(params, dict) and set(params) == keys):
        compliance = [float(params["time_constant"]), float(params["damping_ratio"]),
                      2. if pyramid else 1.]
        if not np.isfinite(compliance).all() or compliance[0] < 2*dt or compliance[1] < .5:
            raise ValueError("expected time_constant >= two timesteps and damping_ratio >= 0.5")
    elif params is not None:
        if not isinstance(params,dict) or set(params) != {"stiffness","damping"}:
            raise ValueError("expected stiffness and damping or time_constant and damping_ratio")
        compliance = [float(params["stiffness"]),float(params["damping"])]
        if not compliance[0] > 0 or not compliance[1] >= 0:
            raise ValueError("invalid contact response")
    return names, labels, (dt,links,colliders,compliance)


def pad_shear_ratios(samples, floor=.1):
    """One ratio per pair of six-axis samples, None without bilateral preload.

    Each sensor's +X must point along the compressive reaction on that pad.
    """
    from ._native import pad_shear_ratios as ratios
    return ratios(samples, floor)


class ContactWorld:
    """Transactional parallel worlds. Impulses are on B, in world coordinates."""
    def __init__(self, scene, count=1, workers=1, *, cuda=False, ordinal=0):
        self._scene = deepcopy(scene)
        self._count = count
        self._ordinal = ordinal
        self._camera = None
        self.joints,self.labels,spec = compile_contact(scene)
        self.dt = spec[0]
        self._collider_count = len(spec[2])
        # Several convex cells can share a single part label. Only the
        # positive-mass owner receives the load, once per body.
        self._owners = {}
        for i, collider in enumerate(spec[2]):
            mount = collider[-1]
            if collider[3] > 0:
                self._owners[self.labels[mount[1]][0]] = i
        self.cuda = cuda
        self._batch = (ContactBatch(*spec,1,1).cuda(count,ordinal) if cuda
                       else ContactBatch(*spec,count,workers))
        self.device = self._batch.device if cuda else "cpu"
        self.cuda_scratch_bytes = self._batch.workspace_bytes if cuda else 0
        self._initial = self._batch.snapshot()
        self._identity = object()

    def snapshot(self):
        return self._identity,self._batch.snapshot()

    def restore(self, snapshot):
        owner,batch = snapshot
        if owner is not self._identity:
            raise ValueError("snapshot belongs to another world")
        if self.cuda:
            self._batch.restore(batch)
        else:
            self._batch = batch.snapshot()
        return self.observe()

    def reset(self):
        if self.cuda:
            self._batch.restore(self._initial)
        else:
            self._batch = self._initial.snapshot()
        return self.observe()

    def observe(self):
        return self._decode(self._batch.observe())

    def sense(self, sensors):
        """Read the last tick as [world][sensor][Fx,Fy,Fz,Tx,Ty,Tz].

        Each spec requires body and optionally part, origin (world metres),
        quat (unit wxyz, sensor to world). Origin defaults to world zero.
        Returns contact reactions only. No target identity or pose is emitted.
        """
        specs = []
        for sensor in sensors:
            if (not isinstance(sensor, dict) or "body" not in sensor or
                    set(sensor) - {"body", "part", "origin", "quat"}):
                raise ValueError("invalid contact sensor specification")
            indices = [i for i, (body, part) in enumerate(self.labels)
                       if body == sensor["body"] and
                       ("part" not in sensor or part == sensor["part"])]
            specs.append((indices, sensor.get("origin", [0.]*3),
                          sensor.get("quat", [1.,0.,0.,0.])))
        return self._batch.sense(specs)

    def step(self, controls, steps=1, *, efforts=None, wrenches=None, observe=True):
        """Hold joint efforts and optional free-body loads for this call only.

        wrenches is one mapping per world, keyed by free body ID.
        Each value is [Fx,Fy,Fz,Tx,Ty,Tz] in world axes (N, N m at COM).
        Use T = offset x F for a force offset from the center of mass.
        """
        loads = None
        if wrenches is not None:
            if len(wrenches) != self._count:
                raise ValueError("expected one wrench map per world")
            loads = []
            for mapping in wrenches:
                if not isinstance(mapping, dict):
                    raise ValueError("expected a wrench dictionary")
                row = [(0.,)*6] * self._collider_count
                for key, value in mapping.items():
                    if key not in self._owners:
                        raise ValueError(f"expected a free body ID, got {key!r}")
                    w = np.asarray(value, dtype=float)
                    if w.shape != (6,) or not np.isfinite(w).all():
                        raise ValueError("expected six finite wrench components")
                    row[self._owners[key]] = w.tolist()
                loads.append(row)
        rows = self._batch.step(controls,steps,efforts,loads,observe)
        return self._decode(rows) if observe else None

    def _view(self):
        if self._camera is None:
            from . import World
            self._camera = World.load(self._scene)
        return self._camera

    def attach_visuals(self, surfaces):
        """Cache one immutable mesh hierarchy for all worlds of this batch."""
        self._view().attach_visuals(surfaces)

    def render(self, width=160, height=120, *, indices=None, **camera):
        """Render selected CPU or CUDA worlds with one CUDA camera batch.

        Results are in requested order, with the tick of the frozen state.
        The camera uses the physics device ordinal by default.
        """
        if indices is None and self._count>256:
            raise ValueError("select at most 256 world indices")
        ids = tuple(range(self._count) if indices is None else indices)
        if not 1 <= len(ids) <= 256 or any(not isinstance(i, (int,np.integer))
                or isinstance(i,bool) or not 0<=i<self._count for i in ids):
            raise ValueError("invalid world selection")
        if "poses" in camera:
            raise ValueError("batch poses come from simulation state")
        camera.setdefault("cuda_device",self._ordinal)
        if camera["cuda_device"] is None:
            raise ValueError("parallel camera requires CUDA")
        rows = self._batch.camera_rows(ids)
        frame = self._view().render(width,height,poses=rows,**camera)
        return dict(frame,indices=ids)

    def release_camera(self):
        """Drop cached geometry and buffers without resetting the physics batch."""
        if self._camera is not None:
            self._camera.close()
            self._camera = None

    def _decode(self, observations):
        return [dict(tick=t,qpos=q,qvel=v,
                     bodies={self.labels[i][0]:dict(pos=p,quat=r,velocity=u,omega=w)
                             for i,p,r,u,w in bodies},
                     contacts=[dict(a=self.labels[a],b=self.labels[b],point=p,normal=n,
                                    depth=d,impulse=j,force=[x/self.dt for x in j])
                               for a,b,p,n,d,j in hits])
                for (t,q,v),bodies,hits in observations]


class ContactReach(IndependentReach):
    """Tracking with free props and feedback from the Rust contact solver."""
    def __init__(self, paths, *, cuda=False):
        if len(set(paths)) != 1:
            raise ValueError("contact tracking requires a single shared training scene")
        super().__init__(paths[:1])
        self.n = len(paths)
        scene = json.loads(Path(paths[0]).read_bytes())
        self.contact_response = scene.get("contact_response")
        self.collision_proxies = scene.get("collision_proxies",{})
        self.cylinder_proxy = scene.get("cylinder_proxy")
        self.batch = ContactWorld(scene,len(paths),min(8,max(1,len(paths)//8)),cuda=cuda)
        self.physics_device = self.batch.device
        if self.robot.names != self.batch.joints:
            raise ValueError("joint order mismatch")

    def obs(self, views):
        return super().obs([(x["tick"],x["qpos"],x["qvel"]) for x in views])
