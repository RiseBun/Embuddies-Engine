"""Retarget a Cartesian demonstration and track it with damped differential IK."""

import argparse, json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from .robot import Robot


def retarget(source, reference, target, backend):
    if backend == "numpy":
        return target @ np.linalg.inv(reference) @ source
    if backend != "isaaclab":
        raise ValueError(backend)
    import torch
    from isaaclab_mimic.datagen.data_generator import (
        transform_source_data_segment_using_object_pose,
    )

    return (
        transform_source_data_segment_using_object_pose(
            *[
                torch.as_tensor(x, dtype=torch.float32)
                for x in (target, source, reference)
            ]
        )
        .cpu()
        .numpy()
    )


def pose(d, body):
    p = np.eye(4)
    p[:3, :3] = d.xmat[body].reshape(3, 3)
    p[:3, 3] = d.xpos[body]
    return p


def track(robot, body, trajectory, drives):
    m = robot.model
    d = mj.MjData(m)
    if m.nkey:
        mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    q, v = np.asarray([robot.joints[k] for k in drives]).T
    indices = [robot.names.index(k) for k in drives]
    jac = np.zeros((6, m.nv))
    commands, poses, states = [], [], []
    for goal in trajectory:
        now = pose(d, body)
        omega = Rotation.from_matrix(goal[:3, :3] @ now[:3, :3].T).as_rotvec()
        err = np.r_[goal[:3, 3] - now[:3, 3], omega]
        mj.mj_jacBody(m, d, jac[:3], jac[3:], body)
        j = jac[:, v]
        delta = j.T @ np.linalg.solve(j @ j.T + 0.0025 * np.eye(6), err)
        u = robot.home.copy()
        u[indices] = d.qpos[q] + np.clip(delta, -0.12, 0.12)
        d.ctrl[:] = np.clip(u, robot.low, robot.high)
        states.append(d.qpos.copy())
        commands.append(d.ctrl.copy())
        poses.append(now)
        mj.mj_step(m, d, nstep=10)
        mj.mj_forward(m, d)
    error = np.linalg.norm(pose(d, body)[:3, 3] - trajectory[-1, :3, 3])
    return dict(
        actions=np.array(commands),
        obs=dict(qpos=np.array(states), eef_pose=np.array(poses), goal=trajectory),
    ), float(error)


def run(xml, tip, out, backend):
    from isaaclab.utils.datasets import HDF5DatasetFileHandler, EpisodeData
    import torch

    robot = Robot(xml)
    m = robot.model
    d = mj.MjData(m)
    if m.nkey:
        mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    body = m.body(tip).id
    home = pose(d, body)
    src = np.repeat(home[None], 90, axis=0)
    src[:, :3, 3] += np.minimum(np.arange(90) / 55, 1)[:, None] * [0.04, 0.03, 0.04]
    ref = src[-1].copy()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    file = HDF5DatasetFileHandler()
    file.create(str(out / "reach.hdf5"), env_name="EmbuddiesReach")
    errors = []

    def tensors(tree):
        if isinstance(tree, dict):
            return {k: tensors(v) for k, v in tree.items()}
        return torch.as_tensor(tree)

    try:
        for shift in np.linspace(-0.06, 0.06, 9):
            dest = ref.copy()
            dest[1, 3] += shift
            path = retarget(src, ref, dest, backend)
            np.testing.assert_allclose(
                path, retarget(src, ref, dest, "numpy"), atol=1e-6
            )
            data, err = track(robot, body, path, list(robot.joints))
            ep = EpisodeData()
            ep.data = tensors(data)
            ep.success = err < 0.015
            file.write_episode(ep)
            errors.append(err)
    finally:
        file.close()
    file.open(str(out / "reach.hdf5"))
    try:
        assert file.get_num_episodes() == 9
        assert len(file.load_episode("demo_0", device="cpu").data["actions"]) == 90
    finally:
        file.close()
    report = dict(
        backend=backend, position_error_m=errors, passed=sum(e < 0.015 for e in errors)
    )
    print(report)
    (out / "report.json").write_text(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("xml")
    p.add_argument("tip")
    p.add_argument("out")
    p.add_argument("--backend", choices=["isaaclab", "numpy"], default="isaaclab")
    run(**vars(p.parse_args()))
