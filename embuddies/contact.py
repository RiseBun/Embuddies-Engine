"""Rigid contact simulation for Engine JSON. No MuJoCo import or MJCF conversion."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np

from ._native import ContactBatch
from .dynamics import mechanism, properties, IndependentReach


def compile_contact(scene):
    scene = deepcopy(scene)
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
        elif kind != "free" or parent is not None or len(body["parts"]) != 1:
            raise ValueError("unsupported fixed frame or compound free body")
        for part in body["parts"]:
            shape = part["kind"]
            scale = float(part.get("scale", 1))
            proxy = shape == "cylinder" and scene.get("cylinder_proxy") == "box"
            collision = part
            if proxy:
                shape = "box"
                collision = dict(size=[2*part["radius"],2*part["radius"],part["height"]])
            if not scale > 0 or shape not in ("box", "sphere"):
                raise ValueError("Rust contact requires boxes and spheres")
            half = (np.array(collision["size"])*0.5 if shape == "box" else
                    np.full(3,part["radius"])) * scale
            offset = np.array(part.get("pos", [0]*3), dtype=float)
            rot = part.get("quat", [1,0,0,0])
            mass = 0.
            if kind == "fixed":
                offset += origins[key]
            if kind == "free":
                if np.any(offset) or rot != [1,0,0,0] or body.get("gravcomp",0):
                    raise ValueError("free primitive must be centered in its body frame")
                mass = properties([part])[0]
                offset,rot = pos,quat
            colliders.append((link,shape=="sphere",half.tolist(),mass,
                              part.get("friction",0.7),offset.tolist(),rot,
                              body.get("velocity",[0]*3),body.get("omega",[0]*3)))
            label = (key, part["id"])
            if label in labels:
                raise ValueError("duplicate collider name")
            labels.append(label)
    dt = scene.get("dt",0.002)
    links = mechanism(dict(bodies=robot))[1][1] if robot else []
    return names, labels, (dt,links,colliders)


class ContactWorld:
    """Transactional parallel worlds. Impulses are on B, in world coordinates."""
    def __init__(self, scene, count=1, workers=1):
        self.joints,self.labels,spec = compile_contact(scene)
        self.dt = spec[0]
        self._batch = ContactBatch(*spec,count,workers)
        self._initial = self._batch.snapshot()
        self._identity = object()

    def snapshot(self):
        return self._identity,self._batch.snapshot()

    def restore(self, snapshot):
        owner,batch = snapshot
        if owner is not self._identity:
            raise ValueError("snapshot belongs to another world")
        self._batch = batch.snapshot()
        return self.observe()

    def reset(self):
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
    def __init__(self, paths):
        if len(set(paths)) != 1:
            raise ValueError("contact tracking requires a single shared training scene")
        super().__init__(paths)
        scene = json.loads(Path(paths[0]).read_bytes())
        self.cylinder_proxy = scene.get("cylinder_proxy")
        self.batch = ContactWorld(scene,len(paths),min(8,max(1,len(paths)//8)))
        if self.robot.names != self.batch.joints:
            raise ValueError("joint order mismatch")

    def obs(self, views):
        return super().obs([(x["tick"],x["qpos"],x["qvel"]) for x in views])
