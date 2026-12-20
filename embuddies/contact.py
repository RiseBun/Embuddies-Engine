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


def compile_physics(scene):
    """Compile inline Engine JSON directly into a reusable Rust template."""
    from ._native import CompiledScene

    def convert(value):
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        raise TypeError(f"unsupported scene value {type(value).__name__}")

    fields = ("bodies", "dt", "collision_proxies", "cylinder_proxy", "contact_response")
    physics = {k: scene[k] for k in fields if k in scene}
    return CompiledScene(json.dumps(physics, allow_nan=False, default=convert).encode())


def compile_contact(scene):
    """Legacy tuple exporter kept for diagnostics and parity checks."""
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


class TactilePolicy:
    """Rust 6-16-1 imitation classifier for paired three-axis forces."""
    FORMAT = "embuddies.pad-force.relu.v1"

    def __init__(self, weights):
        from ._native import tactile_logits
        self._weights = tuple(float(v) for v in weights)
        tactile_logits(self._weights, [])

    @classmethod
    def fit(cls, samples, labels, *, epochs=300, seed=1):
        """Train from paired six-axis readings and boolean expert decisions."""
        from ._native import fit_tactile
        labels = list(labels)
        if not all(isinstance(v, (bool, np.bool_)) for v in labels):
            raise ValueError("expected boolean demonstration labels")
        return cls(fit_tactile(samples, list(map(bool, labels)), epochs, seed))

    def logits(self, samples):
        from ._native import tactile_logits
        return tactile_logits(self._weights, samples)

    def to_dict(self):
        return {"format": self.FORMAT, "weights": list(self._weights)}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.get("format") != cls.FORMAT:
            raise ValueError("unknown tactile policy format")
        if not isinstance(data.get("weights"), list):
            raise ValueError("expected a tactile parameter list")
        return cls(data["weights"])


class ContactWorld:
    """Transactional parallel worlds. Impulses are on B, in world coordinates."""
    def __init__(self, scene, count=1, workers=1, *, cuda=False, ordinal=0):
        self._scene = deepcopy(scene)
        self._count = count
        self._ordinal = ordinal
        self._camera = None
        compiled = compile_physics(scene)
        self.joints, self.labels = compiled.joints, compiled.labels
        self.dt = compiled.dt
        self._collider_count = compiled.colliders
        self._owners = dict(compiled.owners)
        self.cuda = cuda
        self._batch = (compiled.batch(1, 1).cuda(count, ordinal) if cuda
                       else compiled.batch(count, workers))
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
        return self._batch.sense(self._sensor_specs(sensors))

    def _sensor_specs(self, sensors):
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
        return specs

    def step(self, controls, steps=1, *, efforts=None, wrenches=None, observe=True):
        """Hold joint efforts and optional free-body loads for this call only.

        wrenches is one mapping per world, keyed by free body ID.
        Each value is [Fx,Fy,Fz,Tx,Ty,Tz] in world axes (N, N m at COM).
        Use T = offset x F for a force offset from the center of mass.
        """
        loads = self._loads(wrenches)
        rows = self._batch.step(controls,steps,efforts,loads,observe)
        return self._decode(rows) if observe else None

    def _loads(self, wrenches):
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
        return loads

    def tactile_reflex(self, sensors, controls, alternate, horizon, steps=1, *,
                       floor=.1, threshold=.5, confirm=1,
                       wrenches=None, window=None, policy=None):
        """Latch alternate joint targets on sustained shear at two loaded pads.

        Each pad uses local +X for compression. The controller samples before
        each command and acts independently in every world. An optional
        constant disturbance is active on a half-open interval of commands.
        Trigger indices are zero-based, with -1 for worlds that never switch.
        Passing a TactilePolicy replaces the floor and shear test with a
        nonnegative model logit. The confirmation rule still applies.
        """
        if policy is not None:
            if not isinstance(policy, TactilePolicy):
                raise TypeError("expected TactilePolicy")
            if floor != .1 or threshold != .5:
                raise ValueError("learned decisions cannot use a custom shear threshold or floor")
        if window is None:
            window = (0, horizon if wrenches is not None else 0)
        begin, stop = window
        if any(type(x) is not int or x<0 for x in (begin,stop,horizon,steps,confirm)):
            raise ValueError("expected nonnegative integer control indices")
        options = (horizon,steps,begin,stop,floor,threshold,confirm)
        hits, events, state = self._batch.reflex(self._sensor_specs(sensors),controls,
                                                alternate,self._loads(wrenches),options,
                                                None if policy is None else policy._weights)
        return dict(trigger_indices=hits, trigger_download_bytes=events,
                    state_download_bytes=state)

    def tactile_rollout(self, sensors, policy, horizon, steps=1, *, disturbances=None):
        """Advance atomically using only pre-action tactile readings.

        policy(index, readings) returns joint targets or a dictionary with
        controls and optional efforts. disturbances(index) optionally returns
        free-body wrench maps, separate from the policy. The simulator state
        commits only after success. Callback side effects are not rolled back.
        """
        if (type(horizon) is not int or not 1 <= horizon <= 4096 or
                type(steps) is not int or not 1 <= steps <= 512):
            raise ValueError("invalid tactile horizon or steps")
        specs = self._sensor_specs(sensors)

        def command(index, readings):
            action = policy(index, readings)
            efforts = None
            if isinstance(action, dict):
                if "controls" not in action or set(action) - {"controls","efforts"}:
                    raise ValueError("expected controls and optional efforts")
                efforts = action.get("efforts")
                action = action["controls"]
            loads = self._loads(disturbances(index)) if disturbances is not None else None
            return action, efforts, loads

        if self.cuda:
            samples, state = self._batch.tactile_rollout(specs,command,horizon,steps)
        else:
            candidate = self._batch.snapshot()
            for index in range(horizon):
                controls, efforts, loads = command(index,candidate.sense(specs))
                candidate.step(controls,steps,efforts,loads,False)
            self._batch = candidate
            samples = state = 0
        return dict(sensor_download_bytes=samples, state_download_bytes=state)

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
