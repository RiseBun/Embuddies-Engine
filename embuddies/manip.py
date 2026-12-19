"""Contact manipulation in an engine world, with a replaceable robot asset."""

import json, os
from pathlib import Path
from copy import deepcopy
from dataclasses import dataclass
import xml.etree.ElementTree as ET
import numpy as np
from . import native_library
import mujoco as mj
from scipy.spatial.transform import Rotation
from ._native import Native, Manipulation
from .scene import compile_scene, fmt, mesh

TASKS = ("reach", "push", "grasp", "lift", "place", "open")
TOP = 0.125


@dataclass(frozen=True)
class Hand:
    wrist: str = "hand"
    fingers: tuple = ("left_finger", "right_finger")
    actuator: str = "actuator8"
    tcp: float = 0.103
    aperture: float = 0.08


def obj(shape, size, rgba, density=480, friction=0.85):
    out = dict(kind=shape, density=density, friction=friction, rgba=rgba)
    if shape == "box":
        out.update(size=[size] * 3)
    elif shape == "cylinder":
        out.update(radius=size / 2, height=size)
    elif shape == "sphere":
        out.update(radius=size / 2)
    else:
        raise ValueError("unsupported primitive")
    return out


def cell(task, parts, xy=(0.425, -0.06), dest=None):
    if task not in TASKS:
        raise ValueError("unknown manipulation goal")
    if dest is None:
        dest = np.asarray(xy) + ([0.105, 0] if task == "push" else [0, 0.16])

    def box(name, pos, dims, c):
        return dict(id=name, kind="box", size=dims, pos=pos, rgba=c)

    table = dict(
        id="workbench",
        parts=[
            box("deck", [0.475, 0, TOP / 2], [0.60, 0.86, TOP], [0.35, 0.43, 0.52, 1])
        ],
    )
    bodies = [table]
    if task == "open":
        # Passive slide with a raised handle and a moving tray.
        parts = [
            box("knob", [0, 0, 0], [0.034, 0.041, 0.058], [0.89, 0.51, 0.16, 1]),
            box(
                "tray", [0.068, 0, -0.035], [0.18, 0.115, 0.012], [0.25, 0.55, 0.74, 1]
            ),
        ]
        bodies.append(
            dict(
                id="rail",
                parts=[
                    box(
                        "guide",
                        [xy[0] + 0.12, xy[1], TOP + 0.02],
                        [0.2, 0.14, 0.04],
                        [0.16, 0.21, 0.23, 1],
                    )
                ],
            )
        )
        target = dict(
            id="payload",
            joint=dict(
                type="slide",
                axis=[-1, 0, 0],
                range=[0, 0.125],
                damping=4,
                armature=0.02,
            ),
            pos=[*xy, TOP + 0.084],
            parts=parts,
        )
        dest = [xy[0] - 0.105, xy[1]]
    else:
        parts = deepcopy(parts)
        for i, p in enumerate(parts):
            p["id"] = f"piece{i}"
        vs = np.vstack([mesh(p, Path(".")).vertices for p in parts])
        offset = (vs.min(0) + vs.max(0)) / 2
        for p in parts:
            p["pos"] = (np.array(p.get("pos", [0, 0, 0])) - offset).tolist()
        target = dict(
            id="payload",
            joint=dict(type="free"),
            pos=[*xy, TOP + float(np.ptp(vs[:, 2])) / 2 + 0.001],
            parts=parts,
        )
    bodies.append(target)
    return dict(
        name="Panda · " + task,
        robot="panda",
        analytic_collisions=True,
        bodies=bodies,
        task=dict(kind=task, target="payload", support="workbench", dest=list(dest)),
    )


def compile_cell(scene, folder, robot_xml):
    folder = Path(folder)
    if (
        scene["robot"] != "panda"
        or scene["task"]["kind"] not in TASKS
        or scene.get("dt", 0.002) != 0.002
    ):
        raise ValueError("invalid cell")
    dest = np.asarray(scene["task"]["dest"], float)
    if dest.shape != (2,) or not np.isfinite(dest).all():
        raise ValueError("invalid goal")
    base = compile_scene(scene, folder)
    if base.nu:
        raise ValueError("expected passive environment")
    b = base.body(scene["task"]["target"])
    base.body(scene["task"]["support"])
    expected = (
        mj.mjtJoint.mjJNT_SLIDE
        if scene["task"]["kind"] == "open"
        else mj.mjtJoint.mjJNT_FREE
    )
    if b.jntnum[0] != 1 or base.jnt_type[b.jntadr[0]] != int(expected):
        raise ValueError("task joint mismatch")
    arm = Path(robot_xml).resolve()
    root = ET.parse(arm).getroot()
    cfg = root.find("compiler")
    asset = arm.parent / cfg.attrib.get("meshdir", ".")
    if __import__("os").name == "nt":
        cfg.set("meshdir", asset.resolve().as_posix())
    else:
        mount = folder / "robot_assets"
        if not mount.exists():
            mount.symlink_to(asset, target_is_directory=True)
        if mount.resolve() != asset.resolve():
            raise ValueError("robot asset mismatch")
        cfg.set("meshdir", "robot_assets")
    root.find("option").attrib.update(timestep=".002", cone="elliptic", impratio="10")
    child = ET.parse(folder / "world.xml").getroot()
    for name in ["worldbody", "asset"]:
        root.find(name).extend(child.find(name))
    if scene["task"]["kind"] in ("push", "place"):
        ET.SubElement(
            root.find("worldbody"),
            "site",
            name="destination",
            type="cylinder",
            pos=fmt([*dest, TOP + 0.0005]),
            size=".033 .0005",
            rgba="0.17 .92 .59 .65",
        )
    k = root.find("keyframe/key")
    k.set("qpos", k.get("qpos") + " " + fmt(base.qpos0))
    path = folder / "world.xml"
    ET.ElementTree(root).write(path)
    return mj.MjModel.from_xml_path(str(path))


class Control:
    def __init__(self, folder, scene, hand=Hand()):
        path = Path(folder) / "world.xml"
        self.m = m = mj.MjModel.from_xml_path(str(path))
        self.d = d = mj.MjData(m)
        self.hand = hand
        self.wrist = m.body(hand.wrist).id
        self.jaws = [m.body(name).id for name in hand.fingers]
        self.spec = scene["task"]
        self.target = m.body(self.spec["target"]).id
        self.parts = next(
            b["parts"] for b in scene["bodies"] if b["id"] == self.spec["target"]
        )
        self.support = m.body(self.spec["support"]).id
        self.kind = self.spec["kind"]
        self.grip = m.actuator(hand.actuator).id
        self.drives = np.delete(np.arange(m.nu), self.grip)
        joints = m.actuator_trnid[self.drives, 0]
        self.q = m.jnt_qposadr[joints]
        self.v = m.jnt_dofadr[joints]
        self.jac = np.zeros((6, m.nv))
        self.rot = np.diag([1.0, -1.0, -1.0])
        self.frames = []
        self.world = Native(
            native_library(),
            str(path),
            m.opt.timestep,
        )
        self.reset()

    def reset(self):
        m, d = self.m, self.d
        self.state = self.world.keyframe(0)
        self.read()
        self.start = d.xpos[self.target].copy()
        self.dest = np.r_[self.spec["dest"], self.start[2]]
        self.u = m.key_ctrl[0].copy()
        self.initial = self.state
        self.frames = []
        self.monitor = Manipulation(
            self.kind,
            self.start.tolist(),
            self.dest.tolist(),
            10 * m.opt.timestep,
            0.020,
            0.075,
        )
        return self.observe()

    def observe(self):
        # Proprioception and tip loads, no target pose or contact labels for the policy.
        q, v = self.state[3:5]
        return dict(
            qpos=np.array(q)[self.q],
            qvel=np.array(v)[self.v],
            tcp=self.tcp().copy(),
            finger_load=np.array(
                self.frames[-1]["loads"] if self.frames else [0.0, 0.0]
            ),
        )

    def read(self):
        self.d.qpos[:] = self.state[3]
        self.d.qvel[:] = self.state[4]
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)

    def tcp(self):
        return (
            self.d.xpos[self.wrist]
            + self.d.xmat[self.wrist].reshape(3, 3)[:, 2] * self.hand.tcp
        )

    def ik(self, point):
        d, m = self.d, self.m
        delta = point - self.tcp()
        ang = Rotation.from_matrix(
            self.rot @ d.xmat[self.wrist].reshape(3, 3).T
        ).as_rotvec()
        err = np.r_[delta, ang]
        mj.mj_jac(m, d, self.jac[:3], self.jac[3:], self.tcp(), self.wrist)
        j = self.jac[:, self.v]
        dq = j.T @ np.linalg.solve(j @ j.T + 0.001 * np.eye(6), err)
        mj.mj_comVel(m, d)
        bias = np.zeros(m.nv)
        mj.mj_rne(m, d, 0, bias)
        gain = m.actuator_gainprm[self.drives, 0]
        return d.qpos[self.q] + np.clip(dq, -0.14, 0.14) + bias[self.v] / gain

    def step(self, point, opening, stage):
        m = self.m
        u = self.u.copy()
        u[self.drives] = self.ik(point)
        lo, hi = m.actuator_ctrlrange.T
        u[self.grip] = lo[self.grip] + opening * (hi[self.grip] - lo[self.grip])
        self.u = np.clip(u, lo, hi)
        return self.act(self.u, stage, point)

    def act(self, ctrl, stage="policy", point=None):
        self.u = np.asarray(ctrl, float)
        tick, epoch = self.state[:2]
        self.state, pairs = self.world.sample(self.u.tolist(), epoch, tick + 9, 10)
        self.read()
        forces = {tuple(sorted((a, b))): v for a, b, v in pairs}
        left, right, base = [
            forces.get(tuple(sorted((b, self.target))), 0.0)
            for b in [*self.jaws, self.support]
        ]
        x = self.d.xpos[self.target].copy()
        tcp = self.tcp()
        travel = (
            self.d.qpos[self.m.jnt_qposadr[self.m.body_jntadr[self.target]]]
            if self.kind == "open"
            else 0.0
        )
        contacts = [left, right, base]
        loads = [sum(v for a, b, v in pairs if j in (a, b)) for j in self.jaws]
        reward, ok, grasped, lifted, carried, lost, error = self.monitor.step(
            tcp.tolist(), x.tolist(), contacts, travel
        )
        self.frames.append(
            dict(
                stage=stage,
                tick=self.state[0],
                q=self.state[3],
                v=self.state[4],
                action=self.u.tolist(),
                tcp=tcp.tolist(),
                xyz=x.tolist(),
                force=contacts,
                loads=loads,
                error=error,
                travel=float(travel),
                reward=reward,
                success=ok,
                grasped=grasped,
                lifted=lifted,
                carried=carried,
                lost=lost,
            )
        )
        return self.observe(), reward, ok

    def move(self, stage, point, opening, steps, hold=0):
        start = self.tcp()
        for i in range(steps + hold):
            t = min(1.0, (i + 1) / steps)
            self.step(start + (point - start) * (t * t * (3 - 2 * t)), opening, stage)

    def trajectory(self):
        x = self.start.copy()
        up = np.array([0, 0, 0.135])
        if self.kind == "push":
            # Enclose the payload loosely in the travel direction. Front pad arrests overshoot.
            a = np.arctan2(*(self.dest - x)[1::-1])
            self.rot = Rotation.from_euler("z", a).as_matrix() @ np.array(
                [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
            )
        opening = 1.0
        self.move("approach", x + up, opening, 80, 22)
        self.move("reach", x, opening, 46, 20)
        if self.kind == "reach":
            return
        if self.kind == "push":
            body = self.m.body(self.target)
            v = np.vstack([mesh(p, Path(".")).vertices for p in self.parts])
            width = np.ptp(v @ self.rot[:, 1])
            gap = min(1.0, (width + 0.010) / self.hand.aperture)
            self.move("push", self.dest, gap, 80, 14)
            # Close only while at rest on the table. Wait for settling before withdrawing.
            for k in range(32):
                self.step(self.dest, max(0.0, gap - 0.25), "brake")
                if (
                    k >= 10
                    and np.linalg.norm(
                        self.d.qvel[self.m.jnt_dofadr[body.jntadr[0]] :][:3]
                    )
                    < 0.002
                ):
                    break
            self.move("release", self.dest, 1.0, 12, 15)
            self.move("retreat", self.dest + up, 1.0, 42, 32)
            return
        self.move("grasp", x, 0.0, 12, 20)
        if self.kind == "grasp":
            return
        if self.kind == "open":
            self.move("open", self.dest, 0.0, 70, 20)
            return
        self.move("lift", x + up, 0.0, 60, 22)
        if self.kind == "lift":
            return
        self.move("carry", self.dest + up, 0.0, 70, 14)
        self.move("lower", self.dest + [0, 0, 0.008], 0.0, 58, 14)
        self.move("release", self.dest + [0, 0, 0.008], 1.0, 10, 25)
        self.move("retreat", self.dest + up, 1.0, 45, 20)

    def close(self):
        self.world.close()


def simulate(folder, scene):
    c = Control(folder, scene)
    try:
        c.trajectory()
        return dict(
            mode=c.kind,
            frames=c.frames,
            branches=[],
            success=c.frames[-1]["success"],
            initial=dict(q=c.initial[3], v=c.initial[4]),
            oracle_assisted=True,
            tolerance_m=0.02,
            required_m=0.075,
        )
    finally:
        c.close()
