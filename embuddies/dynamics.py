"""Compile isolated driven articulations from Engine scene JSON, without MJCF."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ._native import Articulations
from .robot import Reach


from .scene import RECIPES


def local_mesh(part):
    """Convert a closed surface to body-local SI coordinates, including part pose."""
    from ._native import solid_mesh, sweep, solid_recipe
    if part["kind"] in RECIPES:
        return solid_recipe(json.dumps(part, allow_nan=False))
    raw = (sweep(part["profile"],part["path"]) if part["kind"]=="sweep"
           else (part["vertices"],part["faces"]))
    scale = np.broadcast_to(part.get("scale",1.),(3,)).tolist()
    return solid_mesh(raw,scale,part.get("quat",[1,0,0,0]),part.get("pos",[0,0,0]))


def properties(parts):
    """Compound inertia about COM, including rotated parts and parallel-axis terms."""
    pieces = []
    for p in parts:
        if p["kind"] in ("mesh","sweep",*RECIPES):
            from ._native import mesh_moments
            density = float(p.get("density",600))
            if not np.isfinite(density) or density <= 0:
                raise ValueError("invalid density")
            volume,center,tensor = mesh_moments(local_mesh(p))
            pieces.append((volume*density,np.array(center),density*np.array(tensor)))
            continue
        scale = float(p.get("scale", 1))
        density = float(p.get("density", 600))
        kind = p["kind"]
        if not (scale > 0 and density > 0):
            raise ValueError("invalid scale or density")
        if kind == "box":
            d = np.array(p["size"]) * scale
            if d.shape != (3,) or min(d) <= 0:
                raise ValueError("invalid box")
            volume = d.prod()
            diag = (d @ d - d*d) / 12
        elif kind in ("sphere", "cylinder"):
            r = p["radius"] * scale
            h = p.get("height", 1) * scale
            if min(r, h) <= 0:
                raise ValueError("invalid radius or height")
            if kind == "sphere":
                volume, diag = 4*np.pi*r**3/3, [0.4*r*r]*3
            else:
                xy = r*r/4 + h*h/12
                volume, diag = np.pi*r*r*h, [xy, xy, r*r/2]
        else:
            raise ValueError("native articulated mass requires box, sphere or cylinder")
        mass = volume*density
        q = np.asarray(p.get("quat", [1,0,0,0]), dtype=float)
        if not np.linalg.norm(q) > 1e-10:
            raise ValueError("invalid rotation")
        w,x,y,z = q/np.linalg.norm(q)
        k = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        rot = np.eye(3) + 2*(w*k+k@k)
        pieces.append((mass,np.array(p.get("pos",[0]*3)), mass*rot@np.diag(diag)@rot.T))
    total = sum(m for m,_,_ in pieces)
    if not total > 0:
        raise ValueError("missing link mass")
    com = sum(m*p for m,p,_ in pieces)/total
    inertia = np.zeros((3,3))
    for m,p,tensor in pieces:
        d = p-com
        inertia += tensor + m*((d@d)*np.eye(3)-np.outer(d,d))
    return total, com.tolist(), inertia.tolist()


def body_properties(b):
    if "inertial" not in b:
        return properties(b["parts"])
    data=b["inertial"]
    return float(data["mass"]), data["com"], data["tensor"]


class Dynamics:
    """Rust kinematics and unconstrained inverse dynamics in joint order."""
    def __init__(self,scene):
        self.names,spec=mechanism(scene)
        self.model=Articulations([spec],1)

    def evaluate(self,link,q,v=None,acc=None,point=(0,0,0)):
        zero=[0.]*len(self.names)
        p,r,j,tau=self.model.evaluate(q,zero if v is None else v,zero if acc is None else acc,
                                      self.names.index(link),point)
        return dict(position=np.array(p),rotation=np.array(r).T,
                    jacobian=np.array(j).T,effort=np.array(tau))


def mechanism(scene):
    names, fixed, links = {}, {None:np.zeros(3)}, []
    for b in scene["bodies"]:
        j = b.get("joint", {})
        kind = j.get("type","fixed")
        parent = b.get("parent")
        key = b["id"]
        if key in names or key in fixed:
            raise ValueError("duplicate link")
        if kind == "fixed" and parent in fixed and b.get("quat",[1,0,0,0]) == [1,0,0,0]:
            fixed[key] = fixed[parent]+b.get("pos",[0]*3)
            continue
        if kind == "free" and parent is None:
            continue  # isolated tracking intentionally excludes loose props
        if kind not in ("slide","hinge") or "kp" not in j or parent not in fixed.keys() | names.keys():
            raise ValueError("expected ordered fixed-base position drives")
        m,c,I = body_properties(b)
        offset = (fixed.get(parent,np.zeros(3))+b.get("pos",[0]*3)).tolist()
        coupling = names[j["coupled"]] if "coupled" in j else None
        drive = (j.get("home",0.),j.get("kd",0.),j.get("effort",np.finfo(float).max),coupling)
        if "limit_response" in j:
            params = j["limit_response"]
            keys = ("time_constant","damping_ratio")
            if (not isinstance(params,dict) or set(params)!=set(keys)
                    or any(isinstance(params[k],bool) or not isinstance(params[k],(int,float))
                           for k in keys)):
                raise ValueError("expected numeric time_constant and damping_ratio for limit_response")
            drive += ([float(params[k]) for k in keys],)
        links.append((names.get(parent),kind=="slide",offset,j["axis"],c,
                      b.get("quat",[1,0,0,0]),I,[m,j.get("armature",0),j.get("damping",2),
                      j["kp"],b.get("gravcomp",0)],
                      drive,
                      j["range"]))
        names[key] = len(links)-1
    if not links:
        raise ValueError("no drives")
    return list(names), (scene.get("dt",0.002),links)


class IndependentReach(Reach):
    """No contacts. Track position targets on independent Rust CPU worlds."""
    def __init__(self, paths, decimation=10, workers=None, *, gpu=False):
        specs = {p:mechanism(json.loads(Path(p).read_bytes())) for p in set(paths)}
        names, (dt, links) = specs[paths[0]]
        limits = [l[-1] for l in links]
        for order,(h,other) in specs.values():
            if order != names or h != dt or [l[-1] for l in other] != limits:
                raise ValueError("incompatible tracking scenes")
        self.robot = SimpleNamespace(names=names,joints={k:(i,i) for i,k in enumerate(names)})
        self.q = self.v = np.arange(len(names))
        lo,hi = np.array(limits,dtype=float).T
        self.center,self.scale = (hi+lo)/2,(hi-lo)/2
        self.n,self.decimation = len(paths),decimation
        if workers is None:
            workers = min(8, os.cpu_count() or 1, max(1,self.n//8))
        if gpu:
            indices={k:i for i,k in enumerate(specs)}
            template=Articulations([spec for _,spec in specs.values()],1)
            self.batch=template.cuda(indices=[indices[p] for p in paths])
        else:
            self.batch = Articulations([specs[p][1] for p in paths],workers)

    def score(self, x):
        from ._native import score_reach
        reward, ok = score_reach(np.asarray(x, dtype="<f4").tobytes(), len(self.q))
        return x, np.asarray(reward, dtype="f"), np.asarray(ok, dtype=bool)

    def obs(self, views):
        return super().obs([(tick,None,None,q,v) for tick,q,v in views])

    def reset(self, goals):
        self.goal = np.asarray(goals,dtype="f")
        if self.goal.shape != (self.n,len(self.q)) or not np.all(abs(self.goal)<=1):
            raise ValueError("targets")
        return self.obs(self.batch.reset())

    def close(self):
        self.batch = None


class CudaReach(IndependentReach):
    """Independent joint tracking on NVPTX. No contact or free-body updates."""
    def __init__(self,paths,decimation=10):
        super().__init__(paths,decimation,gpu=True)
        self.physics_device=self.batch.device
        self.commands=np.zeros((self.n,2,len(self.q)),dtype="<f8")

    def step(self,actions):
        u=np.asarray(actions,dtype=float)
        if u.shape!=self.goal.shape or not np.all(abs(u)<=1):
            raise ValueError("normalized actions")
        self.commands[:,0]=self.center+u*self.scale
        data=self.batch.step_bytes(self.commands.tobytes(),self.decimation)
        state=np.frombuffer(data,"<f8").reshape(self.commands.shape)
        x=np.column_stack([(state[:,0]-self.center)/self.scale,
                           state[:,1]/self.scale*.1,self.goal]).astype("f")
        return self.score(x)
