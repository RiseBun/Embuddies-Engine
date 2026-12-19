# Rust mesh pipeline

The default wheel uses Rust for STL and OBJ import/export, collision hulls,
mesh transforms, solid moments and convex cell decomposition. Python supplies
scene descriptions, file handling, array conversions and the MJCF XML parser.
The reference extra installs MuJoCo and its separate legacy asset pipeline.

## Editable parts

```python
from pathlib import Path
from embuddies import _native
from embuddies.contact import ContactWorld

vertices, faces = _native.decode_mesh(
    Path("tool.obj").read_bytes(), "obj", scale=[.001]*3)
part = dict(id="tool_shell", kind="mesh", vertices=vertices, faces=faces,
            rgba=[.25,.35,.45,1], density=600, friction=.7)
body = dict(id="tool", parts=[part], pos=[0,0,.5], joint=dict(type="free"))
world = ContactWorld(dict(bodies=[body]))
print(world.step([[]], 10))
Path("tool-metres.stl").write_bytes(_native.encode_mesh((vertices,faces),"stl"))
```

Input supports binary or ASCII STL and geometry-only OBJ. OBJ faces can use
relative indices and planar polygons. Material references never load other
files. Only coordinates and triangle indices survive mesh export. Retain
scene.json for body transforms, colors, material, joints and task semantics.
Exact coincident vertices are welded. Open surfaces, reversed orientation,
bad indices and degenerate triangles fail solid validation. These checks do
not guarantee absence of self-intersections. Binary STL uses float32.

Set convex=True only when intentionally replacing the entire surface with
a convex collision proxy. The arm importer uses this for collision assets.
Concave objects with openings should keep the original mesh for partitioning.
The hull builder rejects coplanar sets and hulls above 512 vertices.
Decode budgets are 32 MiB and 100000 triangles. Studio has tighter input and
simulation budgets. Oversized collision surfaces may need offline simplification.

## Remote assets

```python
from embuddies.assets import Catalog
catalog = Catalog.remote("cache", manifest_https_url, expected_sha256)
key = catalog.search("tool")[0]
part = catalog.native_part(key, "tool_shell")
cached = catalog.native_part(key, "tool_shell", offline=True)
```

Obtain the manifest digest separately. Only the chosen OBJ/STL is fetched.
The digest, license, source id, version and metres per unit travel with the
inline part. No registry connection or original mesh is required by a saved
scene. Cached PLY and GLB entries still use the optional reference path.

## Verification

Run `cargo test -p emb-geometry --release --locked --test asset`. For an
installed standalone wheel with Studio dependencies and EMB_PANDA_XML, run
`python /path/to/scripts/verify_native_assets.py report.json` outside the
source tree. The check disables imports of MuJoCo, bpy, trimesh, SciPy,
Manifold3D, CoACD and Torch. Pass --prior with a JSON object containing
the former importer's scene and seconds (a list of timed loads including the
cold one) to compare vertex sets, volumes, inertial properties and warm timing.

## Standalone Rust CLI

Build with `cargo build --release --locked -p emb-cli`. Use the binary in
the release directory (not the Python console script). The mesh and [capture](camera.md)
subcommands run independently of Python. For example, put
`{"kind":"box","size":[0.04,0.06,0.08]}` in recipe.json.

```sh
emb mesh recipe.json part.stl
emb mesh part.stl part.obj
emb mesh part.obj scene.json --density 600
emb mesh millimeters.stl --scale 0.001 --convex
```

Inputs are limited to 32 MiB. Lengths after scaling are in metres. Reports
use triangulated volume and uniform density in kg/m^3, including for curved
recipes. Sphere meshes use 16 latitude bands and 32 sectors to fit a convex
cell. JSON output contains one free body and must pass collision partition
limits. JSON input is a modeling recipe, not an exported scene. Output
files must be new. Use --convex only when filling concavities is acceptable.
