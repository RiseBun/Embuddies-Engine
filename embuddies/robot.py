"""Position-driven articulation tasks with batched native simulation."""

import numpy as np
from pathlib import Path
from . import load_model
from . import native_library
from .scene import compile_scene


def chain(dof=3, length=0.16):
    """Horizontal serial arms. Link lengths, drives and targets in SI units."""
    if not 1 <= dof <= 12 or not 0.08 <= length <= 0.28:
        raise ValueError("arm dimensions")
    bodies = []
    for i in range(dof):
        bodies.append(
            dict(
                id=f"link{i}",
                parent=f"link{i-1}" if i else None,
                pos=[length, 0, 0] if i else [-length * dof / 2, 0, 0.2],
                joint=dict(
                    type="hinge",
                    axis=[0, 0, 1],
                    range=[-1, 1],
                    kp=10,
                    damping=0.65,
                    armature=0.015,
                ),
                parts=[
                    dict(
                        id=f"bar{i}",
                        kind="box",
                        size=[length - 0.004, 0.028, 0.03],
                        pos=[length / 2, 0, 0],
                        density=600,
                    )
                ],
            )
        )
    return dict(
        bodies=bodies,
        task=dict(goal=np.linspace(-0.5, 0.5, dof).tolist(), tolerance=0.1, horizon=40),
    )


class Robot:
    """Named actuator groups. Supports tendons for control, scalar joints for tracking."""

    def __init__(self, path):
        import mujoco as mj
        self.path = Path(path).resolve()
        self.model = m = load_model(self.path)
        self.names = [m.actuator(i).name for i in range(m.nu)]
        if not m.nu or not all(self.names) or not m.actuator_ctrllimited.all():
            raise ValueError("require bounded named drives")
        self.low, self.high = m.actuator_ctrlrange.T.copy()
        self.home = (
            m.key_ctrl[0].copy()
            if m.nkey
            else np.clip(np.zeros(m.nu), self.low, self.high)
        )
        self.joints = {}
        for i, name in enumerate(self.names):
            jid = m.actuator_trnid[i, 0]
            if m.actuator_trntype[i] == mj.mjtTrn.mjTRN_JOINT and m.jnt_type[jid] in (
                int(mj.mjtJoint.mjJNT_HINGE),
                int(mj.mjtJoint.mjJNT_SLIDE),
            ):
                self.joints[name] = (m.jnt_qposadr[jid], m.jnt_dofadr[jid])

    def command(self, **values):
        u = self.home.copy()
        for k, v in values.items():
            u[self.names.index(k)] = v
        if not np.all((self.low <= u) & (u <= self.high)):
            raise ValueError("limit")
        return u


class Reach:
    def __init__(self, paths, decimation=10):
        if not paths:
            raise ValueError("empty batch")
        self.robot = r = Robot(paths[0])
        for p in set(paths):
            b = Robot(p)
            m = b.model
            if (
                not np.allclose(m.actuator_gainprm[:, 0], -m.actuator_biasprm[:, 1])
                or not np.all(m.actuator_gainprm[:, 0] > 0)
                or not np.allclose(m.actuator_gear[:, 0], 1)
            ):
                raise ValueError("expected unit-gear position actuators")
            if b.names != r.names or b.joints != r.joints:
                raise ValueError("drive order mismatch")
        if len(r.joints) != len(r.names):
            raise ValueError("reach requires scalar position actuators")
        self.q, self.v = np.array(list(r.joints.values())).T
        self.center = (r.high + r.low) / 2
        self.scale = (r.high - r.low) / 2
        self.n = len(paths)
        self.decimation = decimation
        from ._native import Batch
        self.batch = Batch(
            native_library(),
            [str(p) for p in paths],
            r.model.opt.timestep,
        )

    def obs(self, views):
        q = (np.array([x[3] for x in views])[:, self.q] - self.center) / self.scale
        v = np.array([x[4] for x in views])[:, self.v] / self.scale
        return np.column_stack([q, v * 0.1, self.goal]).astype("f")

    def reset(self, goals):
        self.goal = np.asarray(goals, dtype="f")
        if self.goal.shape != (self.n, len(self.q)) or not np.all(abs(self.goal) <= 1):
            raise ValueError("targets")
        return self.obs(self.batch.reset([True] * self.n))

    def step(self, actions):
        u = np.asarray(actions, dtype=float)
        if u.shape != self.goal.shape or not np.all(abs(u) <= 1):
            raise ValueError("normalized actions")
        x = self.obs(
            self.batch.step((self.center + u * self.scale).tolist(), self.decimation)
        )
        return self.score(x)

    def score(self, x):
        q, v, g = np.split(x, 3, axis=1)
        reward = -np.mean((q - g) ** 2 + 0.02 * v * v, axis=1)
        return x, reward, np.max(abs(q - g), axis=1) < 0.10

    def close(self):
        self.batch.close()
