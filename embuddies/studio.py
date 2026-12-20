"""Single-user Engine Studio. Bind to loopback and use SSH forwarding."""

import signal
import argparse, asyncio, io, json, os, re, secrets, urllib.error
from contextlib import asynccontextmanager
from pathlib import Path
import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response, FileResponse, JSONResponse
from .desk import Desk, geometry, encoded, change
from .design import DEFAULT, Plan, OperationPlan, design, request_plan, rgba

WEB = Path(__file__).parent / "web"


def create(root, endpoint="http://127.0.0.1:8000/v1", model="Qwen/Qwen3.8-27B-FP8", runtime=None):
    nonce = secrets.token_urlsafe(32)
    d = Desk(root,runtime)

    @asynccontextmanager
    async def lifespan(app):
        yield
        d.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def local(request, call_next):
        host = request.headers.get("host", "")
        if not re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::\d{1,5})?", host):
            return Response(status_code=403)
        if request.headers.get("sec-fetch-site") == "cross-site":
            return Response(status_code=403)
        if request.method == "POST":
            if (
                request.headers.get("x-studio") != nonce
                or request.headers.get("origin", f"http://{host}") != f"http://{host}"
            ):
                return Response(status_code=403)
        try:
            res = await call_next(request)
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            AssertionError,
        ) as exc:
            res = JSONResponse({"error": str(exc)[:340]}, status_code=422)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            res = JSONResponse(
                {"error": "EUA 模型服务未就绪，请稍后重试。当前场景已保留。"},
                status_code=503,
            )
        res.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
            }
        )
        return res

    @app.get("/")
    async def index():
        if d.native:
            page=(WEB / "index.html").read_text(encoding="utf8")
            return Response(page.replace('<script src="/three.js"></script><script src="/viewport.js"></script>',""),media_type="text/html")
        return FileResponse(WEB / "index.html")

    @app.get("/studio.js")
    async def js():
        return FileResponse(WEB / "studio.js")

    @app.get("/style.css")
    async def css():
        return FileResponse(WEB / "style.css")

    @app.get("/three.js")
    async def three():
        if d.native:
            return Response(status_code=404)
        return FileResponse(WEB / "three.js",media_type="text/javascript")

    @app.get("/viewport.js")
    async def viewport():
        if d.native:
            return Response(status_code=404)
        return FileResponse(WEB / "viewport.js",media_type="text/javascript")

    @app.get("/visual")
    async def visual(key: str):
        d.guard(key)
        if d.native:
            rows = d.play["frames"] if d.play else [None]
            return dict(scene=d.scene,baked=json.loads((d.folder/"baked.json").read_bytes()),
                        poses=[d.model.poses(row) for row in rows])
        import mujoco as mj
        if d.scene.get("robot") == "panda":
            return {"native":True}
        m=d.model
        scratch=mj.MjData(m)
        ids=[m.body(b["id"]).id for b in d.scene["bodies"]]
        poses=[]
        for row in (d.play["frames"] if d.play else [None]):
            if row is not None: scratch.qpos[:]=row["q"]
            mj.mj_kinematics(m,scratch)
            poses.append(np.column_stack((scratch.xpos[ids],scratch.xquat[ids])).tolist())
        return dict(scene=d.scene, baked=json.loads((d.folder/"baked.json").read_bytes()),poses=poses)

    @app.get("/state")
    async def state():
        return dict(d.summary(), nonce=nonce, model=model)

    @app.get("/job")
    async def status():
        return {"job": d.job()}

    @app.get("/file/{name}")
    async def file(name: str, key: str):
        d.guard(key)
        if name in (
            "policy.pt",
            "policy.emb",
            "policy",
            "report.json",
            "paired.json",
            "rust.json",
            "warp.json",
        ):
            done = sorted(
                d.folder.glob("job-*/report.json"), key=lambda p: p.stat().st_mtime
            )
            if name=="policy" and done:
                name="policy.emb" if d.report(done[-1])["algorithm"]=="rust_ppo" else "policy.pt"
            if not done or not done[-1].with_name(name).is_file():
                return Response(status_code=404)
            return FileResponse(done[-1].with_name(name), filename=name)
        if (
            name not in ["scene.json", "world.xml", "physics.json", "trace.json", "baked.json"]
            or not (d.folder / name).exists()
        ):
            return Response(status_code=404)
        return FileResponse(d.folder / name, filename=name)

    @app.get("/frame")
    async def frame(
        key: str,
        step: int = -1,
        az: float = 115,
        el: float = -26,
        dist: float = 1.6,
        ratio: float = 1.6,
        studio: bool = False,
        gpu: bool = False,
        quality: bool = False,
    ):
        d.guard(key)
        if not -360 <= az <= 360 or not -89 <= el <= 0 or not 0.25 <= dist <= 6:
            raise ValueError("invalid camera")
        return Response(d.frame(step, az, el, dist, ratio,studio,gpu,quality), media_type="image/jpeg")

    @app.post("/action/{op}")
    async def handle(op: str, request: Request, key: str):
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > 3_000_000:
                return Response(status_code=413)
        d.guard(key)
        p = {} if op in ("stl","obj") else json.loads(data)
        if op in ("edit_preview", "edit_batch"):
            if not d.native:
                raise ValueError("native runtime required")
            from .scene import edit_native
            candidate, report = await asyncio.to_thread(edit_native, d.scene, p)
            d.guard(key)
            if op == "edit_preview":
                from .desk import check, task
                from .native_studio import compile_native
                check(candidate)
                preview = compile_native(candidate, None)
                try:
                    task(preview, candidate)
                finally:
                    preview.world.close()
                return report
            d.publish(candidate, None, "EUA / " + str(report["operations"]) + " edits")
            result = await state()
            result["edit_report"] = report
            return result
        if op in ("pick","move_preview","move_body"):
            if not d.native:
                raise ValueError("native viewport required")
            if op!="move_body":
                az,el,dist,ratio=map(float,p["camera"])
                if not np.isfinite(ratio):
                    raise ValueError("invalid ratio")
                params=[az,el,dist,round(max(.6,min(ratio,2.6)),2)]
            if op=="pick":
                frame=int(p.get("step",0))
                row=None
                if d.play:
                    rows=d.play["frames"]
                    if not 0<=frame<len(rows):
                        raise ValueError("invalid timeline frame")
                    row=rows[frame]
                elif frame!=0:
                    raise ValueError("no active timeline")
                hit=d.model.pick(row,params,p["start"],p.get("end",p["start"]),
                                 p.get("axis","screen"),.01 if p.get("snap") else 0.,
                                 bool(p.get("studio")))
                if hit["hit"]:
                    body=next(b for b in d.scene["bodies"] if b["id"]==hit["body"])
                    hit["movable"]=not frame and not body.get("parent") and body.get("joint",{}).get("type","fixed") in ("fixed","free")
                return hit
            body=next((b for b in d.scene["bodies"] if b["id"]==p["body"]),None)
            if not body or body.get("parent") or body.get("joint",{}).get("type","fixed") not in ("fixed","free"):
                raise ValueError("select an independent body")
            pos=np.asarray(p["pos"],float)
            if pos.shape!=(3,) or not np.all(abs(pos)<=10):
                raise ValueError("invalid body position")
            candidate,_=change(d.scene,{body["id"]:dict(pos=pos.tolist())})
            if op=="move_body":
                d.publish(candidate,None,"Move "+body["id"])
                return await state()
            from .native_studio import compile_native
            preview=compile_native(candidate,None)
            try:
                data=preview.frame(None,*params,bool(p.get("studio")),bool(p.get("gpu")),bool(p.get("quality")))
                return Response(data,media_type="image/jpeg")
            finally:
                preview.world.close()
        if op=="export_mesh":
            from ._native import encode_mesh
            fmt=p["format"]
            if fmt not in ("obj","stl"):
                raise ValueError("expected OBJ or STL")
            baked=json.loads((d.folder/"baked.json").read_bytes())
            part=next((item for b in baked["bodies"] if b["id"]==p["body"]
                       for item in b["parts"] if item["id"]==p["id"]),None)
            if part is None:
                raise ValueError("select a saved part")
            payload=await asyncio.to_thread(encode_mesh,(part["vertices"],part["faces"]),fmt)
            return Response(payload,media_type="application/octet-stream",
                            headers={"Content-Disposition":f'attachment; filename="part.{fmt}"'})
        if op == "dataset":
            import tempfile
            from starlette.background import BackgroundTask
            from .native_studio import export_trace
            if not d.native or not d.play:
                raise ValueError("请先在 Rust 工作台执行仿真")
            tmp = tempfile.TemporaryDirectory()
            output = Path(tmp.name)/"trajectory.h5"
            try:
                await asyncio.to_thread(export_trace,d.folder,d.play,output,p.get("gpu") is True,p.get("quality") is True)
                return FileResponse(output,filename=f"{key}.h5",background=BackgroundTask(tmp.cleanup))
            except BaseException:
                tmp.cleanup()
                raise
        if d.native and (op == "cell" or (op == "generate" and p.get("operation"))):
            raise ValueError("Panda 任务请使用参考工作台")
        if op == "generate":
            prompt = p["prompt"].strip()
            if not 1 <= len(prompt) <= 500:
                raise ValueError("请输入 1 到 500 个字")
            operation = p.get("operation", False) is True
            instruction = prompt
            for attempt in range(2):
                plan = await asyncio.to_thread(
                    request_plan,
                    instruction,
                    {} if operation else (d.meta["plan"] or DEFAULT),
                    endpoint,
                    model,
                    operation=operation,
                )
                d.guard(key)
                try:
                    if operation:
                        d.publish(
                            OperationPlan.model_validate(plan).scene(),
                            None,
                            "EUA · " + prompt,
                        )
                    else:
                        d.publish(design(plan), plan, "EUA · " + prompt)
                    break
                except ValueError as exc:
                    if attempt:
                        raise
                    instruction = (
                        prompt
                        + "\n上次方案在物理验证中被拒绝。请调整位置与尺寸："
                        + str(exc)[:160]
                        + "\n"
                        + json.dumps(plan)
                    )
        elif op == "cell":
            from .manip import cell, obj

            parts = [obj("box", 0.045, [0.14, 0.69, 0.56, 1])]
            if p.get("body") and p["task"] != "open":
                source = next(
                    (b for b in d.scene["bodies"] if b["id"] == p["body"]), None
                )
                if not source or source.get("joint", {}).get("type") != "free":
                    raise ValueError("请选择自由物体")
                parts = source["parts"]
            d.publish(cell(p["task"], parts), None, "Panda · " + p["task"])
        elif op == "tabletop":
            if not d.native or not os.getenv("EMB_PANDA_XML"):
                raise ValueError("请先配置本地 Panda 模型")
            from .tabletop import tabletop,run
            from .desk import atomic
            kind=p["kind"]
            mode=p.get("mode","adaptive")
            density=float(p.get("density",300))
            if mode not in ("position","constant","adaptive") or not 1<=density<=20000:
                raise ValueError("无效控制模式或密度")
            rng=np.random.default_rng(p.get("seed"))
            scene=tabletop(os.environ["EMB_PANDA_XML"],
                           rng.uniform([.34,-.145],[.55,.145]).tolist(),kind,
                           float(rng.uniform(.032,.056)),density)
            scene["pick"]["mode"]=mode
            device=p.get("device","cpu")
            if device not in ("cpu","cuda"):
                raise ValueError("unknown pick device")
            result=run(scene,cuda_device=0 if device=="cuda" else None)
            if not result["pixels"]:
                raise ValueError(result["status"])
            d.publish(scene,None,f"Rust {device.upper()} · {mode} · {density:g} kg/m³")
            atomic(d.folder/"trace.json",encoded(result))
            d.play=result
        elif op == "arm_demo":
            if not d.native or not os.getenv("EMB_PANDA_XML"):
                raise ValueError("请配置本地 Panda 模型")
            from .arm_demo import bench,lift
            from .desk import atomic
            scene=bench(os.environ["EMB_PANDA_XML"])
            result=lift(scene)
            d.publish(scene,None,"Rust · Panda")
            atomic(d.folder/"trace.json",encoded(result))
            d.play=result
        elif op == "preset":
            plan = Plan.model_validate(
                dict(
                    DEFAULT,
                    joints=p["joints"],
                    goal=([0.44, 0.26, -0.48, 0.16, -0.24, 0.28][: p["joints"]]),
                )
            ).model_dump()
            d.publish(design(plan), plan, "参数化生成")
        elif op == "restore":
            if p["revision"] not in d.revisions:
                raise ValueError("unknown revision")
            d.select(p["revision"])
        elif op == "json":
            d.publish(p, None, "导入场景")
        elif op in ("stl","obj"):
            unit=request.query_params.get("unit","fit")
            part=geometry(bytes(data),op,unit)
            suffix = secrets.token_hex(3)
            part["id"] = "asset" + suffix
            import copy

            s = copy.deepcopy(d.scene)
            s["bodies"].append(
                dict(
                    id="import" + suffix,
                    pos=[-0.4, -0.25, 0.18],
                    joint=dict(type="free"),
                    parts=[part],
                )
            )
            d.publish(s, None, f"导入 {op.upper()} · {unit}")
        elif op == "geometry":
            from .scene import replace_geometry
            if not d.native:
                raise ValueError("需要原生工作台")
            s = replace_geometry(d.scene,p["id"],p["recipe"])
            d.publish(s,None,"几何建模 · "+p["id"])
        elif op == "edit":
            if not re.fullmatch("#[0-9a-fA-F]{6}", p["color"]):
                raise ValueError("invalid color")
            pos = np.asarray(p["pos"], float)
            if (
                pos.shape != (3,)
                or not np.all(abs(pos) <= 10)
                or not 0.05 <= p["scale"] <= 5
                or not 1 <= p["density"] <= 30000
                or not 0 <= p["friction"] <= 5
            ):
                raise ValueError("属性超出范围")
            part = next(
                (
                    part
                    for b in d.scene["bodies"]
                    for part in b["parts"]
                    if part["id"] == p["id"]
                ),
                None,
            )
            if not part:
                raise ValueError("unknown part")
            values = dict(
                pos=pos.tolist(),
                rgba=rgba(p["color"]),
                density=p["density"],
                friction=p["friction"],
                scale=(np.asarray(part.get("scale", 1)) * p["scale"]).tolist(),
            )
            if "finish" in p:
                if p["finish"] not in ("auto","steel","satin","coat","polymer"):
                    raise ValueError("未知表面处理")
                values["finish"]=p["finish"]
            changes = {p["id"]: values}
            if "origin" in p:
                origin = np.asarray(p["origin"], float)
                if origin.shape != (3,) or not np.all(abs(origin) <= 10):
                    raise ValueError("刚体位置超出范围")
                body = next(b for b in d.scene["bodies"] if part in b["parts"])
                changes[body["id"]] = dict(pos=origin.tolist())
            s, _ = change(d.scene, changes)
            d.publish(s, None, "编辑 " + p["id"])
        elif op == "limit_response":
            from copy import deepcopy
            if not d.native:
                raise ValueError("仅原生后端支持关节限位编辑")
            s = deepcopy(d.scene)
            master = p["id"]
            joints = {b["id"]: b.get("joint",{}) for b in s["bodies"]}
            if (not isinstance(master,str) or joints.get(master,{}).get("type") not in ("slide","hinge")
                    or "coupled" in joints[master]):
                raise ValueError("请选择独立关节或主关节")
            for name,joint in joints.items():
                if name == master or joint.get("coupled") == master:
                    if p["response"] is None:
                        joint.pop("limit_response",None)
                    else:
                        joint["limit_response"] = p["response"]
            d.publish(s,d.meta["plan"],"关节限位")
        elif op == "response":
            if not d.native:
                raise ValueError("仅原生后端支持接触响应编辑")
            s = dict(d.scene)
            if p["response"] is None:
                s.pop("contact_response",None)
            else:
                s["contact_response"] = p["response"]
            d.publish(s,d.meta["plan"],"接触响应")
        elif op == "goal":
            if d.scene.get("robot") == "panda":
                raise ValueError("请选择操作任务")
            import copy

            s = copy.deepcopy(d.scene)
            s["task"]["goal"] = p["goal"]
            d.publish(s, None, "修改关节目标")
        elif op == "train":
            d.train(
                p["mode"], int(p["updates"]), p.get("backend", "contacts" if d.native else "rust"), p.get("worlds"), p.get("curriculum",False)
            )
        elif op == "stop":
            if d.worker and d.worker[0].poll() is None:
                try:
                    if os.name == "nt":
                        d.worker[0].terminate()
                    else:
                        os.killpg(d.worker[0].pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        elif op in ("rua", "policy"):
            d.simulate(op == "policy")
        else:
            return Response(status_code=404)
        return await state()

    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/studio"))
    p.add_argument("--runtime", choices=["reference","rust"])
    p.add_argument("--port", type=int, default=8096)
    p.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    a = p.parse_args()
    uvicorn.run(
        create(a.root, a.endpoint, a.model, a.runtime),
        host="127.0.0.1",
        port=a.port,
        access_log=False,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
