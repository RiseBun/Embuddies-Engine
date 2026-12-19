#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" MUJOCO_GL="${MUJOCO_GL:-egl}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/embuddies/cargo-target}"
cargo check --locked --workspace
cargo test --locked --workspace
cargo build --locked --release -p emb-python --features reference
install -m755 "$CARGO_TARGET_DIR/release/lib_native.so" embuddies/_native.abi3.so
python -m unittest discover -s tests -v
if [[ -n "${BLENDER:-}" ]]; then
    dst="$(mktemp -d)"
    python examples/demo.py "$dst"
    "$BLENDER" -b --python-exit-code 1 -P embuddies/blender.py -- build "$dst"
    "$BLENDER" -b "$dst/design.blend" --python-exit-code 1 --python-expr 'import bpy;o=bpy.data.objects["panel"];o.scale.x=1.2;o.active_material.diffuse_color=(1,0,0,1)' -P embuddies/blender.py -- export "$dst"
    python -m embuddies compile "$dst/edited.json" "$dst/new"
    python - "$dst" <<'PY'
from pathlib import Path
import sys,mujoco as mj,numpy as np
folder=Path(sys.argv[1])
a,b=[mj.MjModel.from_xml_path(str(d/'world.xml')) for d in [folder,folder/'new']]
assert a.njnt==b.njnt==3
assert b.body_mass[1]>a.body_mass[1]
assert b.body_inertia[1].sum()>a.body_inertia[1].sum()
np.testing.assert_allclose(a.body_mass[2:],b.body_mass[2:],rtol=1e-5)
np.testing.assert_allclose(b.geom("panel").rgba,[1,0,0,1])
print("BLENDER_OK",a.body_mass,b.body_mass)
PY
fi
