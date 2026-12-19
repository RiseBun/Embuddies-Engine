"""blender -b [file.blend] -P embuddies/blender.py -- build|export folder"""

import sys, json
from pathlib import Path
import bpy


def build(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = json.loads((folder / "baked.json").read_text())
    bpy.context.scene["emb_scene"] = json.dumps(scene)
    bodies = {}
    for b in scene["bodies"]:
        anchor = bpy.data.objects.new(b["id"], None)
        bpy.context.scene.collection.objects.link(anchor)
        anchor["body_id"] = b["id"]
        bodies[b["id"]] = anchor
        anchor.parent = bodies.get(b.get("parent"))
        anchor.rotation_mode = "QUATERNION"
        anchor.rotation_quaternion = b.get("quat", [1, 0, 0, 0])
        anchor.location = b.get("pos", [0] * 3)
        for p in b["parts"]:
            mesh = bpy.data.meshes.new(p["id"])
            mesh.from_pydata(p["vertices"], [], p["faces"])
            mesh.update()
            obj = bpy.data.objects.new(p["id"], mesh)
            bpy.context.scene.collection.objects.link(obj)
            obj.parent = anchor
            obj["part_id"] = p["id"]
            mat = bpy.data.materials.new(p["id"])
            mat.diffuse_color = p["rgba"]
            obj.data.materials.append(mat)
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "design.blend"))


def export(folder):
    scene = json.loads(bpy.context.scene["emb_scene"])
    graph = bpy.context.evaluated_depsgraph_get()

    def lookup(key):
        items = [(x[key], x) for x in bpy.context.scene.objects if key in x]
        if len(dict(items)) != len(items):
            raise ValueError("duplicate " + key)
        return dict(items)

    bodies = lookup("body_id")
    parts = lookup("part_id")
    for b in scene["bodies"]:
        obj = bodies[b["id"]]
        if obj.parent != bodies.get(b.get("parent")):
            raise ValueError("edit hierarchy via scene.json")
        loc, rot, scale = obj.matrix_local.decompose()
        if max(abs(x - 1) for x in scale) > 1e-6:
            raise ValueError("scale individual parts only")
        b.update(pos=list(loc), quat=list(rot))
        for p in b["parts"]:
            part = parts[p["id"]].evaluated_get(graph)
            mat = obj.matrix_world.inverted() @ part.matrix_world
            mesh = part.to_mesh()
            try:
                mesh.calc_loop_triangles()
                p.update(
                    vertices=[list(mat @ v.co) for v in mesh.vertices],
                    faces=[list(t.vertices) for t in mesh.loop_triangles],
                    rgba=list(part.active_material.diffuse_color),
                )
            finally:
                part.to_mesh_clear()
    (folder / "edited.json").write_text(json.dumps(scene, allow_nan=False))


if __name__ == "__main__":
    op, path = sys.argv[sys.argv.index("--") + 1 :]
    {"build": build, "export": export}[op](Path(path).resolve())
