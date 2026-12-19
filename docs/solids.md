# Native constructive solids

A recipe is a closed solid in local metres. The CLI accepts a single recipe.
For a scene, put the recipe fields on a part with a unique id. The native
wheel uses the same Rust evaluation in Studio, the physics compiler and the
agent API. No files, expressions or scripts are evaluated inside recipes.

    emb mesh examples/plate.json
    emb mesh examples/plate.json plate.obj
    emb mesh examples/plate.json object.json

The CLI JSON output is a baked free object. Retain the input recipe to edit
it. In native Studio select a part, open the solid modelling section, append
a box or cylinder, edit dimensions/positions and commit. Existing pose,
finish, density and friction belong to the outer part. Saving creates a new
revision, including updated convex cells. Bodies with manual inertias are
locked in this editor. Saving material or pose changes is a separate action.

    from embuddies.scene import replace_geometry
    from embuddies import World
    old = {"kind": "box", "size": [.32,.24,.04]}
    tool = {"kind": "cylinder", "radius": .045, "height": .1, "sectors": 16}
    edited = replace_geometry(scene, part_id, {"kind":"difference", "operands":[old,tool]})
    world = World.load(edited)
    world.close()

Union keeps any operand, intersection requires all operands, and difference
subtracts the union of all subsequent operands from the first. Inputs include
boxes, polygonal cylinders, lathe profiles, sweeps and closed indexed meshes.
Each nested operand supports scale, wxyz quat and pos, applied in that order.
The outer pose stays on the part. Recompute after changing parameters.

The solver splits cells by face planes, classifies interiors by solid angle,
cancels shared facets and checks output winding and volume. The collider
compiler separately checks the total volume of the convex partition. Use
well-conditioned, consistently oriented inputs without self-intersections.
This is floating point polyhedral CSG. Empty results and excessive complexity
fail explicitly. Limits include depth 8, 64 nodes, 2–16 operands, 96 distinct
planes per operation, 4096 arrangement cells, and 8192 output triangles.
Dense scans and default sphere tessellations exceed these limits. Simplify
before authoring. Legacy reference Boolean operations using external files
can request backend "manifold" explicitly. Native recipes never use it.

CUDA contact scenes allow at most 32 colliders in total. The 48-sided bore
uses 48 convex pieces, so use the 16-sided example for CUDA dynamics.
The camera has a separate budget. Run scripts/verify_solids.py OUTPUT from
an installed native wheel with CUDA, then scripts/compare_solids.py OUTPUT
with the reference wheel and MuJoCo 3.3.1. The latter replays the same
convex partition with independent contact dynamics.
