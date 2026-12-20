"""Studio projects. Persistent immutable revision directories, scratch render data."""

import io, json, os, secrets, tempfile, time, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from . import _native
from .native_studio import NativeScene, compile_native
from . import load_model
from . import World
from .scene import compile_scene, SHAPES, GEOMETRY
from .design import DEFAULT, design, rgba
from .live import change
from .rua import advance


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)


def read(path):
    return json.loads(path.read_bytes())


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()


def geometry(data,format="stl",unit="fit"):
    """Fit the authored surface in a 120 mm cube for interactive placement."""
    if unit not in ("fit","m","mm"):
        raise ValueError("expected fit, m or mm")
    vertices,faces = _native.decode_mesh(data,format,scale=[.001 if unit=="mm" else 1.]*3,
                                         fit=.12 if unit=="fit" else None)
    return dict(kind="mesh",vertices=vertices,faces=faces,rgba=rgba("#BD96FB"))


def check(scene):
    if (
        not isinstance(scene, dict)
        or not isinstance(scene.get("bodies"), list)
        or not 1 <= len(scene["bodies"]) <= 48
    ):
        raise ValueError("需要有效的场景 JSON")
    if len(encoded(scene)) > 3_000_000:
        raise ValueError("场景文件过大")
    parts = [p for b in scene["bodies"] for p in b["parts"]]
    if len(parts) > 120:
        raise ValueError("零件数量超出限制")
    for p in parts:
        if p["kind"] not in SHAPES:
            raise ValueError("请导出自包含的场景或 baked.json")
        if p["kind"] == "mesh":
            v = np.asarray(p["vertices"], float)
            f = np.asarray(p["faces"])
            if (
                v.ndim != 2
                or v.shape[1] != 3
                or f.ndim != 2
                or f.shape[1] != 3
                or len(f) > 10000
                or f.dtype.kind not in "iu"
                or f.min() < 0
                or f.max() >= len(v)
            ):
                raise ValueError("无效网格")
        if p["kind"] == "sweep" and len(p["profile"]) * len(p["path"]) > 5000:
            raise ValueError("截面过大")
    if not 0.0001 <= scene.get("dt", 0.002) <= 0.01:
        raise ValueError("仿真步长超出范围")


def limits(model):
    return model.limits if isinstance(model, NativeScene) else model.actuator_ctrlrange


def task(model, scene):
    if scene.get("robot") == "panda":
        return np.array([]), []
    goal = np.asarray(scene.get("task", {}).get("goal", []), float)
    if not model.nu:
        return [], []
    if (
        goal.shape != (model.nu,)
        or not np.isfinite(goal).all()
        or np.any(goal < limits(model)[:, 0])
        or np.any(goal > limits(model)[:, 1])
    ):
        raise ValueError("每个驱动都需要一个限位内的目标")
    if isinstance(model, NativeScene):
        return goal, model.indices
    return goal, model.jnt_qposadr[model.actuator_trnid[:, 0]]


def rollout(path, m, scene, policy=None):
    goal, idx = task(m, scene)
    if not m.nu:
        raise ValueError("场景没有驱动器")
    lo, hi = limits(m).T
    center, scale = (hi + lo) / 2, (hi - lo) / 2
    native = isinstance(m, NativeScene)
    vi = idx if native else m.jnt_dofadr[m.actuator_trnid[:, 0]]
    w = World.load(path, timestep=m.dt if native else m.opt.timestep)
    logs = []
    rows = []
    try:
        first = w.observe()

        def score(q):
            return float(np.max(abs(np.asarray(q)[idx] - goal)))

        def record(o, action=None):
            rows.append(
                dict(tick=o.tick, action=action, q=list(o.qpos), v=list(o.qvel), error=score(o.qpos))
            )

        record(first)
        ctrl = np.clip(np.array(first.qpos)[idx], lo, hi).tolist()
        with ThreadPoolExecutor(1) as pool:
            for _ in range(6 if policy is None else 48):
                if policy is None:
                    q = np.asarray(w.observe().qpos)[idx]
                    tails = [
                        [np.clip(q + k * (goal - q), lo, hi).tolist()] * 70
                        for k in (0.3, 0.5, 0.7, 0.85, 1.0, 1.1, 1.2, 1.35)
                    ]
                    report = advance(w, pool, [ctrl] * 10, tails, score, on_prefix=record)
                    logs.append(report)
                    ctrl = tails[report["selected"]][0]
                    count = 69
                else:
                    o = w.observe()
                    x = np.r_[
                        (np.array(o.qpos)[idx] - center) / scale,
                        np.array(o.qvel)[vi] * 0.1 / scale,
                        (goal - center) / scale,
                    ]
                    ctrl = np.clip(center + scale * policy(x), lo, hi).tolist()
                    count = 10
                for i in range(count):
                    o = w.step(ctrl)
                    if o.tick % 10 == 0:
                        record(o,ctrl)
        return dict(
            mode="RUA" if policy is None else "Policy",
            frames=rows,
            branches=logs,
            success=max(r["error"] for r in rows[-5:]) < 0.1,
        )
    finally:
        w.close()


class Desk:
    def __init__(self, root, runtime=None):
        runtime = runtime or ("reference" if _native.HAS_MUJOCO else "rust")
        if runtime not in ("reference", "rust") or (runtime == "reference" and not _native.HAS_MUJOCO):
            raise ValueError("requested Studio runtime is unavailable")
        self.native = runtime == "rust"
        self.root = Path(root).resolve()
        self.root.mkdir(exist_ok=True, parents=True)
        self.worker = None
        self.renderer = None
        self.history = self.root / ("history-rust.json" if self.native else "history.json")
        self.revisions = read(self.history) if self.history.exists() else []
        if self.revisions:
            self.select(self.revisions[-1])
        else:
            self.publish(design(DEFAULT), DEFAULT, "初始场景")

    def close(self):
        if self.native and hasattr(self, "model"):
            self.model.world.close()
        if self.renderer:
            self.renderer.close()
        self.renderer = None

    def guard(self, key):
        if key != self.key:
            raise ValueError("场景已更新，请刷新后重试")

    def select(self, key):
        if key not in self.revisions:
            raise ValueError("未知版本")
        folder = self.root / key
        model = (NativeScene(read(folder / "physics.json"),read(folder / "scene.json")) if self.native
                 else load_model(folder / "world.xml"))
        meta = read(folder / "meta.json")
        scene = read(folder / "scene.json")
        self.close()
        self.key, self.folder, self.model, self.meta, self.scene = (
            key,
            folder,
            model,
            meta,
            scene,
        )
        self.play = (
            read(folder / "trace.json") if (folder / "trace.json").exists() else None
        )

    def publish(self, scene, plan, note):
        check(scene)
        key = secrets.token_hex(8)
        folder = self.root / key
        with tempfile.TemporaryDirectory(dir=self.root) as stage:
            if self.native:
                m = compile_native(scene, stage)
                task(m, scene)
                m.world.close()
            else:
                import mujoco as mj
                if scene.get("robot") == "panda":
                    from .manip import compile_cell

                    if not os.getenv("EMB_PANDA_XML"):
                        raise ValueError("请先配置 EMB_PANDA_XML")
                    m = compile_cell(scene, stage, os.environ["EMB_PANDA_XML"])
                else:
                    m = compile_scene(scene, stage)
                task(m, scene)
                d = mj.MjData(m)
                if m.nkey:
                    mj.mj_resetDataKeyframe(m, d, 0)
                mj.mj_forward(m, d)
                if any(c.dist < -0.002 for c in d.contact):
                    raise ValueError("初始碰撞穿透超过 2 mm，未修改当前版本")
            meta = dict(note=note, plan=plan, created=time.time())
            Path(stage, "meta.json").write_bytes(encoded(meta))
            os.replace(stage, folder)
        self.revisions.append(key)
        self.select(key)
        atomic(self.history, encoded(self.revisions))

    @staticmethod
    def report(path):
        info = read(path)
        paired = path.with_name("paired.json")
        if paired.exists():
            info["paired"] = read(paired)
        return info

    def job(self):
        if self.worker is None or (
            self.worker[2] != self.key and self.worker[0].poll() is not None
        ):
            done = sorted(
                self.folder.glob("job-*/report.json"), key=lambda f: f.stat().st_mtime
            )
            return (
                dict(version=self.key, status="done", report=self.report(done[-1]))
                if done
                else None
            )
        proc, folder, rev = self.worker
        code = proc.poll()
        info = (
            read(folder / "progress.json")
            if (folder / "progress.json").exists()
            else {}
        )
        rounds = folder / "rounds.jsonl"
        if not info and rounds.exists():
            # Ignore a partially written final line while the Rust runner is active.
            with rounds.open("rb") as stream:
                stream.seek(max(0, rounds.stat().st_size - 65536))
                lines = stream.read().split(b"\n")
            if len(lines) > 1 and lines[-2]:
                row = json.loads(lines[-2])
                info = {k: row[k] for k in ("done", "total", "reward")}
        return dict(
            version=rev,
            status="running" if code is None else "done" if code == 0 else "error",
            report=self.report(folder / "report.json") if code == 0 else None,
            **info,
        )

    def train(self, mode, updates, backend="rust", worlds=None, curriculum=False):
        if type(curriculum) is not bool or (curriculum and backend not in ("contacts","independent","cuda","cuda_contacts")):
            raise ValueError("curriculum requires native physics")
        if backend in ("cuda","cuda_contacts"):
            if not self.native or not _native.HAS_CUDA_KERNEL:
                raise ValueError("需要启用 CUDA 的原生工作台")
            if self.model.nu>12:
                raise ValueError("CUDA 最多支持 12 个关节")
        if self.native and backend not in ("contacts","independent","cuda","cuda_contacts"):
            raise ValueError("原生工作台支持 Rust 关节训练和接触训练")
        if worlds is None:
            worlds = 1024 if backend in ("cuda","cuda_contacts") else 128 if backend == "warp" else (8 if os.name == "nt" else 32)
        if type(worlds) is not int or not 1 <= worlds <= (
            4096 if backend in ("cuda","cuda_contacts") else 1024 if backend == "warp" else 256
        ):
            raise ValueError("并行世界数超出范围")
        if self.scene.get("robot") == "panda":
            raise ValueError("关节跟踪训练器无法训练接触任务")
        gpu_actor=mode=="rust_ppo_cuda"
        if gpu_actor:
            if backend not in ("cuda","cuda_contacts"):
                raise ValueError("CUDA policy requires CUDA physics")
            mode="rust_ppo"
        if mode=="rust_ppo" and not self.native:
            raise ValueError("Rust PPO requires native Studio")
        if mode not in ("ppo", "bc", "rust_ppo") or not 1 <= updates <= 300:
            raise ValueError("训练参数无效")
        if self.worker and self.worker[0].poll() is None:
            raise ValueError("已有训练任务正在运行")
        if not self.model.nu:
            raise ValueError("缺少可训练关节")
        data = self.folder / ("scene.json" if backend in ("contacts","independent") else "world.xml")
        if self.native:
            data = self.folder / "physics.json"
        out = self.folder / ("job-" + secrets.token_hex(5))
        binary = os.environ.get("EMB_NATIVE_CLI")
        if binary and self.native and mode == "rust_ppo" and backend == "contacts" and curriculum:
            executable = Path(binary)
            if not executable.is_absolute() or not executable.is_file():
                raise ValueError("EMB_NATIVE_CLI must name an absolute executable")
            args = [str(executable), "ppo", str(data), str(data), str(out),
                    "--worlds", str(worlds), "--updates", str(updates)]
            with out.with_suffix(".log").open("xb") as log:
                proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, start_new_session=os.name != "nt")
            self.worker = proc, out, self.key
            return
        out.mkdir()
        args = [
            sys.executable,
            "-m",
            "embuddies",
            "train",
            str(out),
            "--mode",
            mode,
            "--updates",
            str(updates),
            "--train",
            str(data),
            "--test-xml",
            str(data),
        ]
        if curriculum:
            args.append("--curriculum")
        env = os.environ.copy()
        if backend == "warp":
            if not os.getenv("EMB_WARP_PATH"):
                raise ValueError("未配置 Warp 环境")
            env["EMB_REFERENCE_PATH"] = os.getenv("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                os.environ["EMB_WARP_PATH"] + os.pathsep + os.getenv("PYTHONPATH", "")
            )
            args += ["--warp-worlds", str(worlds)]
        elif backend in ("rust", "independent", "contacts","cuda","cuda_contacts"):
            if backend in ("cuda","cuda_contacts"):
                args.append("--cuda-physics")
                if gpu_actor:
                    args.extend(["--device","cuda"])
                # Optional CUDA Torch interpreter. Never source paths from a scene.
                if mode!="rust_ppo" and env.get("EMB_CUDA_PYTHON"):
                    interpreter=Path(env["EMB_CUDA_PYTHON"])
                    if not interpreter.is_absolute() or not interpreter.is_file():
                        raise ValueError("invalid EMB_CUDA_PYTHON interpreter")
                    args[0]=str(interpreter)
                    args.extend(["--device","cuda"])
                    env["PYTHONPATH"]=str(Path(__file__).resolve().parent.parent)
                    env["PYTHONDONTWRITEBYTECODE"]="1"
            if backend in ("contacts","cuda_contacts"):
                from .contact import compile_physics
                native_scene = self.model.scene if self.native else self.scene
                template = compile_physics(native_scene)
                if backend=="cuda_contacts" and template.colliders>512:
                    raise ValueError("CUDA contacts require at most 512 colliders")
                native_path = out / "contact-scene.json"
                atomic(native_path, encoded(native_scene))
                args = [str(native_path) if x == str(data) else x for x in args]
                args.append("--contacts")
            if backend == "independent":
                args.append("--independent")
            args += ["--worlds", str(worlds)]
        else:
            raise ValueError("unknown backend")
        with open(out / "log", "wb") as f:
            proc = subprocess.Popen(
                args,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=os.name != "nt",
            )
        self.worker = proc, out, self.key

    def simulate(self, trained):
        if self.scene.get("robot") == "panda":
            if trained:
                raise ValueError("请使用接触任务策略")
            from .manip import simulate

            result = simulate(self.folder, self.scene)
            atomic(self.folder / "trace.json", encoded(result))
            self.play = result
            return
        policy = None
        if trained:
            root = self.folder
            jobs = sorted(
                root.glob("job-*/report.json"), key=lambda p: p.stat().st_mtime
            )
            if not jobs:
                raise ValueError("请先完成当前版本的训练")
            report=read(jobs[-1])
            if report.get("algorithm")=="rust_ppo":
                from hashlib import sha256
                raw=jobs[-1].with_name("policy.emb").read_bytes()
                if sha256(raw).hexdigest()!=report["policy_sha256"]:
                    raise ValueError("policy checksum mismatch")
                actor=_native.RustPolicy(raw)
                if actor.dof!=self.model.nu:
                    raise ValueError("policy dimension mismatch")
                def policy(x):
                    return np.asarray(actor.predict(x.tolist()))
            else:
                import torch
                from .learn import network
                saved = torch.load(
                    jobs[-1].with_name("policy.pt"), map_location="cpu", weights_only=True
                )
                net = network(self.model.nu, self.model.nu)
                net.load_state_dict(saved["policy"])
                net.eval()

                def policy(x):
                    return net(torch.tensor(x, dtype=torch.float32)).tanh().detach().numpy()

        source = self.folder / ("physics.json" if self.native else "world.xml")
        result = rollout(source, self.model, self.scene, policy)
        atomic(self.folder / "trace.json", encoded(result))
        self.play = result

    def summary(self):
        m = self.model

        def part(b, p, visual=False):
            return dict(
                id=p["id"],
                body=b["id"],
                kind=p["kind"],
                visual=visual,
                finish=p.get("finish","auto"),
                recipe=({k:p[k] for k in GEOMETRY if k in p}
                        if self.native and not visual and "inertial" not in b else None),
                color=p.get("rgba", [0.35, 0.55, 0.8, 1]),
                pos=p.get("pos", [0, 0, 0]),
                density=p.get("density", 600),
                friction=p.get("friction", 0.7),
                scale=p.get("scale", 1.0),
            )

        return dict(
            key=self.key,
            version=self.revisions.index(self.key) + 1,
            history=self.revisions,
            meta=self.meta,
            name=str(self.scene.get("name", "导入场景"))[:48],
            runtime="rust" if self.native else "reference",
            proxies=m.proxies if self.native else {},
            limit_joints=[
                dict(id=b["id"],type=j["type"],response=j.get("limit_response"),
                     followers=[c["id"] for c in self.scene["bodies"]
                                if c.get("joint",{}).get("coupled")==b["id"]])
                for b in self.scene["bodies"]
                if (j:=b.get("joint",{})).get("type") in ("slide","hinge") and "coupled" not in j
            ] if self.native else [],
            response=self.scene.get("contact_response") if self.native else None,
            dt=m.dt if self.native else m.opt.timestep,
            contact=(
                self.scene["task"]["kind"]
                if self.scene.get("robot") == "panda"
                else None
            ),
            cuda_pick=self.native and _native.HAS_CUDA_KERNEL,
            cuda_physics=self.native and _native.HAS_CUDA_KERNEL and m.nu<=12,
            arm_demo=self.native and bool(os.getenv("EMB_PANDA_XML")),
            coupled={i:m.world.joints.index(b["joint"]["coupled"])
                     for i,b in enumerate([x for x in self.scene["bodies"]
                                          if x.get("joint",{}).get("type") in ("hinge","slide")])
                     if "coupled" in b["joint"]} if self.native else {},
            panda=not self.native and bool(os.getenv("EMB_PANDA_XML")),
            nu=m.nu,
            bodies=[
                dict(
                    id=b["id"],
                    mass_properties=m.mass_properties[b["id"]] if self.native else None,
                    mass=m.mass[b["id"]] if self.native else float(m.body(b["id"]).mass[0]),
                    pos=b.get("pos", [0, 0, 0]),
                    joint=b.get("joint", {}).get("type", "fixed"),
                    parts=[part(b, p) for p in b["parts"]],
                    visuals=[part(b,p,True) for p in b.get("visuals",[])] if self.native else [],
                )
                for b in self.scene["bodies"]
            ],
            goals=task(m, self.scene)[0].tolist() if m.nu else [],
            limits=limits(m).tolist(),
            trace=self.play,
            trained=any(self.folder.glob("job-*/report.json")),
            job=self.job(),
            default_worlds=8 if os.name == "nt" else 32,
            warp=not self.native and bool(os.getenv("EMB_WARP_PATH")),
        )

    def frame(self, frame, az, el, dist, ratio=1.6, studio=False, gpu=False, quality=False):
        m = self.model
        ratio = round(max(0.6, min(ratio, 2.6)), 2)
        if self.native:
            row = None
            if self.play and frame >= 0:
                rows = self.play["frames"]
                row = rows[min(frame,len(rows)-1)]
            return m.frame(row,az,el,dist,ratio,studio,gpu,quality)
        import mujoco as mj
        height = round(min(1024, 1120 / ratio))
        width = round(ratio * height)
        if (
            self.renderer
            and self.renderer.width != width
            or self.renderer
            and self.renderer.height != height
        ):
            self.close()
        if self.renderer is None:
            m.vis.global_.offwidth = width
            m.vis.global_.offheight = height
            m.geom_size[m.geom("floor").id, :2] = 0
            m.vis.quality.shadowsize = 2048
            m.vis.headlight.ambient[:] = [0.38, 0.38, 0.4]
            m.vis.headlight.diffuse[:] = [0.58, 0.58, 0.58]
            m.geom_rgba[m.geom("floor").id] = [0.115, 0.133, 0.168, 1]
            self.renderer = mj.Renderer(m, height, width)
        d = mj.MjData(m)
        if m.nkey:
            mj.mj_resetDataKeyframe(m, d, 0)
        if self.play and frame >= 0:
            row = self.play["frames"][min(len(self.play["frames"]) - 1, frame)]
            d.qpos[:] = row["q"]
            d.qvel[:] = row["v"]
        mj.mj_forward(m, d)
        camera = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(m, camera)
        camera.lookat[:] = (
            [0.33, 0, 0.27] if self.scene.get("robot") == "panda" else [0, 0, 0.25]
        )
        camera.distance = dist * max(0.82, 1.14 / ratio)
        camera.azimuth = az
        camera.elevation = el
        self.renderer.update_scene(d, camera=camera)
        buf = io.BytesIO()
        Image.fromarray(self.renderer.render()).save(buf, "JPEG", quality=90)
        return buf.getvalue()
