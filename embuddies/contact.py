"""Rigid contact simulation for Engine JSON. No MuJoCo import or MJCF conversion."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np

from ._native import ContactBatch, convex_cells
from .dynamics import mechanism, properties, IndependentReach, local_mesh


def convex_geometry(part):
    """Triangulate the convex envelope once during scene preparation."""
    from scipy.spatial import ConvexHull, QhullError
    vertices, _ = local_mesh(part)
    v = np.asarray(vertices)
    try:
        hull = ConvexHull(v)
    except QhullError as error:
        raise ValueError("degenerate collision hull") from error
    if len(hull.vertices)>512:
        raise ValueError("collision hull exceeds 512 vertices. Simplify the surface first.")
    faces = hull.simplices.copy()
    a,b,c = v[faces].transpose(1,0,2)
    flip = (np.cross(b-a,c-a)*hull.equations[:,:3]).sum(axis=1)<0
    faces[flip] = faces[flip,::-1]
    index = np.full(len(v),-1)
    index[hull.vertices] = np.arange(len(hull.vertices))
    return v[hull.vertices].tolist(), index[faces].tolist()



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
            total, center, tensor = properties(body["parts"])
        for part in body["parts"]:
            shape = part["kind"]
            cells = [None]
            offset = np.array(part.get("pos", [0]*3), dtype=float)
            rot = part.get("quat", [1,0,0,0])
            if shape in ("mesh","sweep"):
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
    if params is not None:
        if not isinstance(params,dict) or set(params) != {"stiffness","damping"}:
            raise ValueError("expected contact_response stiffness and damping")
        compliance = [float(params["stiffness"]),float(params["damping"])]
        if not compliance[0] > 0 or not compliance[1] >= 0:
            raise ValueError("invalid contact response")
    return names, labels, (dt,links,colliders,compliance)


class ContactWorld:
    """Transactional parallel worlds. Impulses are on B, in world coordinates."""
    def __init__(self, scene, count=1, workers=1, *, cuda=False, ordinal=0):
        self.joints,self.labels,spec = compile_contact(scene)
        self.dt = spec[0]
        self.cuda = cuda
        self._batch = (ContactBatch(*spec,1,1).cuda(count,ordinal) if cuda
                       else ContactBatch(*spec,count,workers))
        self.device = self._batch.device if cuda else "cpu"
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

    def step(self, controls, steps=1):
        return self._decode(self._batch.step(controls,steps))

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
