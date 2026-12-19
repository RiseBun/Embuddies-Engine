"""Retarget a Cartesian demonstration and track it with damped differential IK."""

import argparse, json
from pathlib import Path
import numpy as np
from . import _native


def retarget(source, reference, target, backend="rust"):
    if backend == "rust":
        return np.asarray(_native.retarget(source, reference, target))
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
    import mujoco as mj
    from scipy.spatial.transform import Rotation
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


def mechanism(source):
    from .dynamics import Dynamics
    if isinstance(source, dict):
        scene = source
    elif Path(source).suffix.lower() == ".xml":
        from .arm_import import import_arm
        scene = import_arm(source)
    else:
        scene = json.loads(Path(source).read_bytes())
    if any(b.get("joint", {}).get("type") == "free" for b in scene["bodies"]):
        raise ValueError("demonstrations require an isolated fixed-base articulation")
    import hashlib
    from .dynamics import mechanism as compile_model
    dyn = Dynamics(scene)
    encoded = json.dumps(compile_model(scene), default=lambda v: v.tolist(),
                         sort_keys=True, allow_nan=False)
    dyn.fingerprint = hashlib.sha256(encoded.encode()).hexdigest()
    return dyn


def generate(source, tip, out, trajectory=None, reference=None, targets=None,
             point=(0., 0., 0.), steps=10, tolerance=0.015, angle=0.1, workers=4):
    """Retarget SE(3) paths. Each episode starts from an independent home state."""
    import h5py
    import tempfile
    if not (0 < tolerance < np.inf and 0 < angle <= np.pi):
        raise ValueError("invalid success threshold")
    dyn = mechanism(source)
    link = dyn.names.index(tip)
    home = dyn.model.reset()[0][1]
    if trajectory is None:
        start = dyn.evaluate(tip, home, point=point)
        a = np.eye(4)
        a[:3, :3], a[:3, 3] = start["rotation"], start["position"]
        trajectory = np.repeat(a[None], 90, axis=0)
        trajectory[:, :3, 3] += np.minimum(np.arange(90)/55, 1)[:, None]*[.04,.03,.04]
    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim != 3 or trajectory.shape[1:] != (4,4) or not len(trajectory):
        raise ValueError("expected T x 4 x 4 trajectory")
    if reference is None:
        reference = trajectory[-1]
    if targets is None:
        targets = np.repeat(np.asarray(reference, dtype=float)[None], 9, axis=0)
        targets[:, 1, 3] += np.linspace(-.06,.06,9)
    if not isinstance(workers, int) or not 1 <= workers <= 32 or len(trajectory) > 32768:
        raise ValueError("expected 1..32 workers and at most 32768 frames")
    def batches():
        from itertools import islice
        it = iter(targets)
        width = min(workers, 32768 // len(trajectory))
        while batch := list(islice(it, width)):
            yield from dyn.model.demonstrations(link, point, trajectory, reference, batch, steps)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    errors, angles, passed = [], [], 0
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        file = Path(tmp)/"reach.hdf5"
        with h5py.File(file, "w") as h:
            data = h.create_group("data")
            data.attrs.update(backend="rust", tip=tip, drives=json.dumps(dyn.names),
                              point=point, steps=steps, home=home, model_sha256=dyn.fingerprint)
            for i, (path, samples, err, rot) in enumerate(batches()):
                q, poses, actions = zip(*samples)
                ep = data.create_group(f"demo_{i}")
                ok = err < tolerance and rot < angle
                ep.attrs.update(success=ok, num_samples=len(q), position_error_m=err,
                                rotation_error_rad=rot)
                ep["actions"] = actions
                obs = ep.create_group("obs")
                obs["qpos"], obs["eef_pose"], obs["goal"] = q, poses, path
                errors.append(err)
                angles.append(rot)
                passed += int(ok)
            if not errors:
                raise ValueError("no targets")
            data.attrs["total"] = len(errors)*len(trajectory)
        file.replace(out/"reach.hdf5")
    report = dict(backend="rust", position_error_m=errors, rotation_error_rad=angles,
                  passed=passed, episodes=len(errors))
    (out/"report.json").write_text(json.dumps(report))
    return report


def run(xml, tip, out, backend="rust"):
    if backend == "rust":
        report = generate(xml, tip, out)
        print(report)
        return report
    import mujoco as mj
    from .robot import Robot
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
    p.add_argument("--backend", choices=["rust", "isaaclab", "numpy"], default="rust")
    run(**vars(p.parse_args()))
