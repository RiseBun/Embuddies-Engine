# Physics Core 2.0 compatibility preview

Target: MuJoCo 3.3.1, commit a209134315dda126a714529bfa80f7478902644d.
See THIRD_PARTY.md and licenses/MuJoCo-3.3.1.txt. The safe Rust crate
emb-core2 runs independently of the reference installation. Existing
simulate, Studio and CUDA batch commands still use the prior engine.

## Reproduce from a clean full upstream checkout

Use the matching Python mujoco==3.3.1, NumPy, tree-sitter, tree-sitter-c,
tree-sitter-cpp, a C compiler, stable Rust and rustfmt for development.

    python scripts/core2_inventory.py ../mujoco-3.3.1
    python scripts/core2_layout.py ../mujoco-3.3.1 --cc cc
    cargo test --locked -p emb-core2
    cargo build --locked --release -p emb-cli
    python scripts/compare_core2.py target/release/emb --export vectors.gz
    python scripts/replay_core2.py target/release/emb vectors.gz

core2-inventory.json maps function definition candidates to file, line,
symbol, SHA256 and Rust implementation. Macro expansion and C++ parser
recovery can affect counts. The api map tracks planned public surface.
A mapped name means a Rust counterpart exists, without implying binary
interoperability. Field flags indicate selected records. ABI assertions
check 64-bit layout and enum values against generated C probes.

## Protocol

Run emb core2 with one JSON request per line. Example:

    {"op":"position","types":[1],"qpos":[1,0,0,0],"qvel":[0,0,1],"dt":0.002}

Joint codes are free=0, ball=1, slide=2, hinge=3. Output contains normalized
start, integrated position and finite-difference velocity. For op=state
supply dimensions (nq, nv, na, nu, nbody, neq, nmocap, nuserdata, npluginstate), full (flattened
integration state), mask and optionally set (packed replacement). See
scripts/compare_core2.py for exact fixtures. Invalid inputs terminate the
stream with an error. Keyframe storage uses a packed Rust row internally.

All 8192 masks are compared on one mixed model. Pose tests cover 256
inputs with absolute tolerance 1e-10. Neither covers the full model space.
Next dependencies are owned model/data allocation, reset, kinematics,
inertia and constraint assembly, contacts, solver and integrators. Keep
the preview isolated until end-to-end trajectories pass upstream comparisons.
