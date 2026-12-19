"""Aligned RGB-D ingestion, camera-space geometry, and offline transfer checks."""

import argparse, json, os, tempfile
from pathlib import Path
import h5py
import numpy as np
import mujoco as mj
from . import load_model
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from .scene import compile_scene


def ingest(manifest, out):
    from PIL import Image

    manifest = Path(manifest)
    data = json.loads(manifest.read_text())
    root = manifest.resolve().parent

    def read(name):
        p = (root / name).resolve()
        if not p.is_relative_to(root):
            raise ValueError("path outside capture")
        with Image.open(p) as image:
            return np.array(image)

    w, h = data["size"]
    k = np.asarray(data["intrinsics_px"], float)
    if (
        data["model"] != "aligned_rgbd"
        or len(k) != 4
        or not np.isfinite(k).all()
        or min(k[:2]) <= 0
        or not data["frames"]
    ):
        raise ValueError("aligned RGB-D with pinhole intrinsics required")
    with tempfile.NamedTemporaryFile(dir=Path(out).parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with h5py.File(path, "w") as f:
            n = len(data["frames"])
            f.attrs.update(
                source="capture",
                intrinsics_px=k,
                schema="embuddies.rgbd.v1",
                depth_unit="m",
            )
            rgb = f.create_dataset("rgb", (n, h, w, 3), dtype="u1", compression="lzf")
            depth = f.create_dataset("depth", (n, h, w), dtype="f4", compression="lzf")
            times = []
            for i, row in enumerate(data["frames"]):
                c = read(row["rgb"])
                z = read(row["depth"]).astype("f") * float(data["depth_units_m"])
                if (
                    c.shape != (h, w, 3)
                    or z.shape != (h, w)
                    or not np.isfinite(z).all()
                    or z.min() < 0
                    or z.max() == 0
                ):
                    raise ValueError("invalid frame")
                rgb[i] = c
                depth[i] = z
                if "time_s" in row:
                    times.append(row["time_s"])
            if times:
                if (
                    len(times) != n
                    or not np.isfinite(times).all()
                    or np.any(np.diff(times) <= 0)
                ):
                    raise ValueError("timestamps")
                f["time_s"] = times
        os.replace(path, out)
    finally:
        path.unlink(missing_ok=True)


def reconstruct(capture, folder, rows=8, cols=12, pose=None, subdivisions=2):
    """Fronto-parallel surface patches, no claim of semantic or dynamic inference."""
    with h5py.File(capture) as f:
        z = f["depth"][0]
        rgb = f["rgb"][0]
        fx, fy, cx, cy = f.attrs["intrinsics_px"]
    rot = Rotation.from_matrix([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    origin = np.array([0.0, 0.0, 3.0])
    if pose is not None:
        H = np.asarray(pose, float)
        if (
            H.shape != (4, 4)
            or not np.allclose(H[3], [0, 0, 0, 1])
            or not np.allclose(H[:3, :3].T @ H[:3, :3], np.eye(3))
            or np.linalg.det(H[:3, :3]) < 0
        ):
            raise ValueError("invalid camera to world")
        rot = Rotation.from_matrix(H[:3, :3])
        origin = H[:3, 3]
    h, w = z.shape
    parts = []
    rays = []
    probes = []
    if not (
        0 < rows <= h
        and 0 < cols <= w
        and 0 <= subdivisions <= 4
        and rows * cols * 4**subdivisions <= 4096
    ):
        raise ValueError("patch budget")
    reserved = np.zeros_like(z, dtype=bool)
    reserved[2::8, 2::8] = True
    for y, x in np.argwhere(reserved & (z > 0)):
        probes.append((rot.apply([(x - cx) / fx, (y - cy) / fy, 1]), float(z[y, x])))
    cells = [
        (ys, xs, 0)
        for ys in np.array_split(np.arange(h), rows)
        for xs in np.array_split(np.arange(w), cols)
    ]
    for ys, xs, depth in cells:
        window = z[np.ix_(ys, xs)]
        mask = (window > 0) & ~reserved[np.ix_(ys, xs)]
        if depth < subdivisions and min(len(xs), len(ys)) >= 8 and mask.any():
            low, high = np.percentile(window[mask], [10, 90])
            if high - low > max(0.025, 0.02 * low) or mask.mean() < 0.85:
                cells.extend(
                    (y, x, depth + 1)
                    for y in np.array_split(ys, 2)
                    for x in np.array_split(xs, 2)
                )
                continue
        if mask.mean() < 0.5:
            continue
        d = float(np.median(window[mask]))
        ray = np.array([(xs.mean() - cx) / fx, (ys.mean() - cy) / fy, 1])
        color = rgb[np.ix_(ys, xs)][mask].mean(0) / 255.0
        parts.append(
            dict(
                id=f"patch{len(parts)}",
                kind="box",
                pos=(ray * d + [0, 0, 0.005]).tolist(),
                size=[d * len(xs) / fx, d * len(ys) / fy, 0.01],
                rgba=[*color.tolist(), 1],
            )
        )
        rays.append((rot.apply(ray), d))
    scene = dict(
        camera=origin.tolist(),
        axes=np.r_[rot.apply([1, 0, 0]), rot.apply([0, -1, 0])].tolist(),
        bodies=[
            dict(
                id="surfaces",
                pos=origin.tolist(),
                quat=np.roll(rot.as_quat(), 1).tolist(),
                parts=parts,
            )
        ],
    )
    m = compile_scene(scene, folder)
    # mj_ray ignores alpha-zero collision hulls. Only change the probe model.
    m.geom_rgba[m.geom_group == 3, 3] = 1.0
    data = mj.MjData(m)
    mj.mj_forward(m, data)

    def measure(rays):
        errors = []
        for ray, d in rays:
            gid = np.array([-1], np.int32)
            distance = mj.mj_ray(
                m,
                data,
                origin,
                ray / np.linalg.norm(ray),
                np.array([0, 0, 0, 1, 0, 0], np.uint8),
                1,
                -1,
                gid,
            )
            if distance > 0:
                errors.append(abs(distance / np.linalg.norm(ray) - d))
        return errors

    errors = measure(rays)
    held = measure(probes)
    if not errors:
        raise ValueError("no ray hit")
    return dict(
        patches=len(parts),
        hits=len(errors),
        held_rays=len(probes),
        held_hits=len(held),
        held_median_m=float(np.median(held)) if held else None,
        held_p90_m=float(np.percentile(held, 90)) if held else None,
        median_center_ray_error_m=float(np.median(errors)),
        max_center_ray_error_m=float(max(errors)),
    )


def identify(xml, commands, qpos, decimation=1):
    """Fit positive viscous damping on the prefix and score held-out suffix. Reset pose required."""
    m = load_model(xml)
    d = mj.MjData(m)
    u, q = np.asarray(commands), np.asarray(qpos)
    if (
        len(u) < 10
        or u.shape != (len(u), m.nu)
        or q.shape != (len(u) + 1, m.nq)
        or not np.isfinite(q).all()
        or not np.isfinite(u).all()
        or not np.allclose(q[0], m.qpos0)
        or not isinstance(decimation, int)
        or decimation < 1
    ):
        raise ValueError("trajectory alignment")
    if m.nv != m.nq or np.any(np.ptp(q[: int(0.7 * len(u))], axis=0) < 1e-5):
        raise ValueError("need excited scalar joints")
    cut = int(0.7 * len(u))

    def residual(logd, stop):
        m.dof_damping[:] = np.exp(logd)
        mj.mj_resetData(m, d)
        errors = []
        for t, action in enumerate(u[:stop]):
            d.ctrl[:] = action
            mj.mj_step(m, d, nstep=decimation)
            errors.append(d.qpos - q[t + 1])
        return np.asarray(errors)

    x = np.log(m.dof_damping.clip(1e-4, 1e3))
    fit = least_squares(
        lambda v: residual(v, cut).ravel(), x, bounds=(-12, 10), max_nfev=60
    )
    if not fit.success or np.linalg.matrix_rank(fit.jac) < m.nv:
        raise ValueError("unidentifiable fit")

    def held(v):
        return float(np.abs(residual(v, len(u))[cut:]).mean())

    return dict(
        damping=np.exp(fit.x).tolist(), held_before=held(x), held_after=held(fit.x)
    )


def shadow(robot, names, times, actions, slew):
    """Offline rejection only. Never connects to actuators."""
    t, u, limits = map(lambda a: np.asarray(a, float), (times, actions, slew))
    if (
        list(names) != robot.names
        or t.ndim != 1
        or len(t) < 2
        or u.shape != (len(t), len(names))
        or limits.shape != (len(names),)
        or not all(np.isfinite(v).all() for v in [t, u, limits])
        or np.any(np.diff(t) <= 0)
        or np.any(limits <= 0)
    ):
        raise ValueError("invalid replay contract")
    if not np.all((robot.low <= u) & (u <= robot.high)) or np.any(
        abs(np.diff(u, axis=0)) > np.diff(t)[:, None] * limits
    ):
        raise ValueError("command or slew exceeds limit")
    return u.copy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "real.h5"
    ingest(args.manifest, path)
    result = reconstruct(path, args.out)
    print(result)
    (args.out / "rays.json").write_text(json.dumps(result))
