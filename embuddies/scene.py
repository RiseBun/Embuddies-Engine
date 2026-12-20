"""Portable scene graph. SI units, local body frames, wxyz rotations."""

import json
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path
import numpy as np
from ._native import sweep, scene_transaction


RECIPES = ("difference", "union", "intersection", "lathe", "bevel")
SHAPES = ("box", "sphere", "cylinder", "mesh", "sweep", *RECIPES)
GEOMETRY = ("kind", "size", "height", "radius", "vertices", "faces", "profile",
            "sectors", "path", "operands", "source", "segments")


def edit_native(scene, request):
    """Return a new checked scene and an edit report, leaving the input unchanged."""
    from ._native import edit_scene

    def convert(x):
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        raise TypeError(f"unsupported value {type(x).__name__}")

    doc, report = edit_scene(json.dumps(scene, allow_nan=False, default=convert),
                             json.dumps(request, allow_nan=False, default=convert))
    return json.loads(doc), json.loads(report)


def replace_geometry(scene, part_id, recipe):
    """Replace local geometry, retaining identity, pose, material and revision input."""
    if not isinstance(recipe, dict) or recipe.get("kind") not in SHAPES or set(recipe)-set(GEOMETRY):
        raise ValueError("invalid recipe, edit pose and material separately")
    result = deepcopy(scene)
    matches = [(b,p) for b in result["bodies"] for p in b["parts"] if p["id"] == part_id]
    if len(matches)!=1 or "inertial" in matches[0][0]:
        raise ValueError("expected one part without a locked inertia override")
    _, part = matches[0]
    for key in GEOMETRY:
        part.pop(key, None)
    part.update(deepcopy(recipe))
    if part["kind"] in RECIPES:
        from .dynamics import local_mesh
        local_mesh(part)
    return result


def edit(scene, body, part, **changes):
    result = deepcopy(scene)
    by_id = {b["id"]: b for b in result["bodies"]}
    target = by_id[body]
    if part is not None:
        target = {p["id"]: p for p in target["parts"]}[part]
    if "id" in changes:
        raise ValueError("stable ids cannot be changed")
    target.update(changes)
    return result


def mesh(p, root):
    import trimesh as tm

    kind = p["kind"]
    if kind == "box":
        m = tm.creation.box(extents=p["size"])
    elif kind == "cylinder":
        m = tm.creation.cylinder(radius=p["radius"], height=p["height"], sections=32)
    elif kind == "sphere":
        m = tm.creation.icosphere(subdivisions=2, radius=p["radius"])
    elif kind == "sweep":
        m = tm.Trimesh(*sweep(p["profile"], p["path"]))
    elif kind == "file":
        path = (root / p["file"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("outside asset directory")
        m = tm.load_mesh(path)
    elif kind == "mesh":
        m = tm.Trimesh(p["vertices"], p["faces"])
    elif kind in RECIPES:
        if p.get("backend") == "manifold" and kind in ("union","difference","intersection"):
            m = getattr(tm.boolean, kind)(
                [mesh(x, root) for x in p["operands"]], engine="manifold"
            )
        else:
            from .dynamics import local_mesh
            return tm.Trimesh(*local_mesh(p), process=False)
    else:
        raise ValueError(kind)
    m.apply_scale(p.get("scale", 1.0))
    m.apply_transform(tm.transformations.quaternion_matrix(p.get("quat", [1, 0, 0, 0])))
    m.apply_translation(p.get("pos", [0, 0, 0]))
    if not m.is_volume or not np.isfinite(m.vertices).all():
        raise ValueError("solid watertight mesh required")
    return m


def bake(scene, root=Path(".")):
    out = json.loads(scene_transaction(json.dumps(scene, allow_nan=False), "{}")[0])
    for b in out["bodies"]:
        for i, p in enumerate(b["parts"]):
            m = mesh(p, Path(root))
            b["parts"][i] = dict(
                id=p["id"],
                kind="mesh",
                vertices=m.vertices.tolist(),
                faces=m.faces.tolist(),
                rgba=p.get("rgba", [0.35, 0.55, 0.8, 1]),
                density=p.get("density", 600.0),
                friction=p.get("friction", 0.7),
            )
    return out


def hulls(m):
    import trimesh as tm

    if m.is_convex:
        return [m.convex_hull]
    import coacd

    coacd.set_log_level("error")
    pieces = coacd.run_coacd(
        coacd.Mesh(m.vertices, m.faces), threshold=0.05, max_convex_hull=24, seed=0
    )
    if not pieces:
        raise ValueError("empty decomposition")
    return [tm.Trimesh(v, f).convex_hull for v, f in pieces]


def fmt(x):
    a = np.asarray(x, float)
    if not np.isfinite(a).all():
        raise ValueError("non-finite")
    return " ".join("%.12g" % v for v in a.ravel())


def compile_scene(scene, folder, root=Path(".")):
    import mujoco as mj

    baked = bake(scene, root)
    recipes = {p["id"]: p for b in scene["bodies"] for p in b["parts"]}
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    xml = ET.Element("mujoco", model="embuddies")
    add = ET.SubElement
    add(xml, "compiler", angle="radian", autolimits="true")
    add(xml, "option", timestep=fmt(scene.get("dt", 0.002)))
    assets = add(xml, "asset")
    world = add(xml, "worldbody")
    add(world, "light", pos="0 0 2")
    add(
        world,
        "camera",
        name="main",
        pos=fmt(scene.get("camera", [0, -1, 0.9])),
        xyaxes=fmt(scene.get("axes", [1, 0, 0, 0, 0.6, 0.8])),
    )
    add(world, "geom", name="floor", type="plane", size="2 2 .01", rgba=".52 .52 .52 1")
    actuators = add(xml, "actuator")
    bodies = {None: world}
    for b in baked["bodies"]:
        key = b["id"]
        body = add(
            bodies[b.get("parent")],
            "body",
            name=key,
            gravcomp=fmt(b.get("gravcomp", 0.0)),
            pos=fmt(b.get("pos", [0] * 3)),
            quat=fmt(b.get("quat", [1, 0, 0, 0])),
        )
        bodies[key] = body
        j = b.get("joint", {})
        kind = j.get("type", "fixed")
        if kind == "free":
            add(body, "freejoint", name=key)
        elif kind in ("slide", "hinge"):
            limits = fmt(j["range"])
            add(
                body,
                "joint",
                name=key,
                type=kind,
                axis=fmt(j["axis"]),
                range=limits,
                damping=fmt(j.get("damping", 2)),
                armature=fmt(j.get("armature", 0)),
            )
            if "kp" in j:
                add(
                    actuators,
                    "position",
                    name=key,
                    joint=key,
                    kp=fmt(j["kp"]),
                    ctrlrange=limits,
                )
        elif kind != "fixed":
            raise ValueError(kind)
        for p in b["parts"]:
            m = mesh(p, root)
            name = p["id"]
            if p["density"] <= 0 or p["friction"] < 0:
                raise ValueError("invalid material")
            add(assets, "mesh", name=name, vertex=fmt(m.vertices), face=fmt(m.faces))
            add(
                body,
                "geom",
                type="mesh",
                name=name,
                mesh=name,
                group="2",
                contype="0",
                conaffinity="0",
                density="0",
                rgba=fmt(p["rgba"]),
            )
            recipe = recipes[name]
            scale = recipe.get("scale", 1.0)
            kind = recipe["kind"]
            if (
                scene.get("analytic_collisions")
                and kind in ("box", "sphere", "cylinder")
                and np.isscalar(scale)
                and scale > 0
            ):
                if kind == "box":
                    size = np.array(recipe["size"]) / 2
                elif kind == "sphere":
                    size = np.array([recipe["radius"]])
                else:
                    size = np.array([recipe["radius"], recipe["height"] / 2])
                add(
                    body,
                    "geom",
                    name=name + "_h0",
                    type=kind,
                    size=fmt(size * scale),
                    pos=fmt(recipe.get("pos", [0] * 3)),
                    quat=fmt(recipe.get("quat", [1, 0, 0, 0])),
                    group="3",
                    rgba="0 0 0 0",
                    density=fmt(p["density"]),
                    friction=fmt([p["friction"], 0.005, 0.0001]),
                )
                continue
            for k, h in enumerate(hulls(m)):
                label = f"{name}_h{k}"
                add(
                    assets,
                    "mesh",
                    name=label,
                    vertex=fmt(h.vertices),
                    face=fmt(h.faces),
                )
                add(
                    body,
                    "geom",
                    name=label,
                    mesh=label,
                    type="mesh",
                    group="3",
                    rgba="0 0 0 0",
                    density=fmt(p["density"]),
                    friction=fmt([p["friction"], 0.005, 0.0001]),
                )
    text = ET.tostring(xml, encoding="unicode")
    model = mj.MjModel.from_xml_string(text)
    (folder / "scene.json").write_text(json.dumps(scene, allow_nan=False))
    (folder / "baked.json").write_text(json.dumps(baked, allow_nan=False))
    (folder / "world.xml").write_text(text)
    return model
