"""Compare two independent URDF imports over a contact-free 500-step motion."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import mujoco as mj
import numpy as np


def audit(binary):
    source = Path(__file__).resolve().parents[1] / "examples/inspection.urdf"
    with tempfile.TemporaryDirectory() as folder:
        scene = Path(folder) / "scene.json"
        actions = Path(folder) / "commands.json"
        env = dict(os.environ, EMB_PYTHON=str(Path(folder) / "absent"))
        subprocess.run([binary, "urdf", source, scene], env=env, check=True)
        doc = json.loads(scene.read_text())
        from embuddies.arm_import import import_arm
        assert import_arm(source) == doc
        time = np.arange(500) * 0.002
        u = np.column_stack([0.32*np.sin(5*time), 0.035*(1-np.cos(6*time))])
        actions.write_text(json.dumps(u.tolist()))
        rows = [json.loads(x) for x in subprocess.check_output(
            [binary, "simulate", scene, actions], env=env).splitlines()]
    assert len(rows) == 501 and rows[0]["joints"] == ["beam", "slider"]
    assert rows[0]["initial_penetration"] == 0
    from embuddies import World
    world = World.load(source)
    try:
        assert world.backend == "rust" and tuple(rows[0]["joints"]) == world.joints
        snap = world.snapshot()
        for action, row in zip(u, rows[1:]):
            obs = world.step(action.tolist())
            np.testing.assert_allclose(obs.qpos, row["qpos"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(obs.qvel, row["qvel"], atol=1e-12, rtol=0)
        world.restore(snap)
        assert world.observe().tick == 0
    finally:
        world.close()
    model = mj.MjModel.from_xml_path(str(source))
    assert mj.__version__ == "3.3.1" and model.nq == 2
    assert [model.joint(i).name for i in range(2)] == doc["urdf"]["joints"]
    model.opt.timestep = rows[0]["dt"]
    for i, body in enumerate(doc["bodies"][1:]):
        ref = model.body(body["id"])
        inertia = body["inertial"]
        np.testing.assert_allclose(ref.mass, inertia["mass"], atol=1e-12)
        np.testing.assert_allclose(ref.ipos, inertia["com"], atol=1e-12)
        np.testing.assert_allclose(ref.pos, body["pos"], atol=1e-12)
        np.testing.assert_allclose(model.jnt_axis[i], body["joint"]["axis"], atol=1e-12)
    # Match implicit servo damping and explicit spring forces in the linear regime.
    model.dof_damping[:] += [0.5, 2.0]
    def compare(label):
        data = mj.MjData(model)
        error = np.zeros(2)
        for target, row in zip(u, rows[1:]):
            data.qfrc_applied[:] = (target - data.qpos) * [10., 100.]
            mj.mj_step(model, data)
            assert not data.ncon and not row["ncon"]
            error = np.maximum(error, [
                max(abs(data.qpos-row["qpos"])), max(abs(data.qvel-row["qvel"]))])
        print(label, "500 steps max |dq|, |dv|", error)
        return error

    raw = compare("URDF direct")
    # Analytic Rz(0) Ry(0.2) Rx(0.1) and two-body parallel axis theorem.
    # Use the fixture constants, never one importer as the other's oracle.
    a, b = np.cos(.1), np.sin(.1)
    c, d = np.cos(.2), np.sin(.2)
    r = np.array([[c,d*b,d*a],[0,a,-b],[-d,c*b,c*a]])
    v = np.array([.1,.04,0])
    tensor = (r @ np.diag([.001,.004,.0041]) @ r.T + .0001*np.eye(3)
              + .2*((v@v)*np.eye(3)-np.outer(v,v)))
    np.testing.assert_allclose(tensor, doc["bodies"][1]["inertial"]["tensor"],
                               atol=1e-12, rtol=0)
    beam = model.body("beam")
    matrix = np.empty(9)
    mj.mju_quat2Mat(matrix, beam.iquat)
    basis = matrix.reshape(3,3)
    imported = basis @ np.diag(beam.inertia) @ basis.T
    print("direct tensor max delta", np.max(np.abs(imported-tensor)))
    eig, rot = np.linalg.eigh(tensor)
    if np.linalg.det(rot) < 0:
        rot[:,0] *= -1
    beam.inertia[:] = eig
    mj.mju_mat2Quat(beam.iquat, rot.ravel())
    mj.mj_setConst(model, mj.MjData(model))
    matched = compare("analytic inertia")
    # Re-read a portable file through both importers, without patching its inertias.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "link_frame.urdf"
        subprocess.run([binary, "urdf-normalize", source, path], env=env, check=True)
        portable = import_arm(path)
        for original, normalized in zip(doc["bodies"][1:], portable["bodies"][1:]):
            np.testing.assert_allclose(original["inertial"]["tensor"],
                                       normalized["inertial"]["tensor"], atol=1e-14, rtol=0)
        model = mj.MjModel.from_xml_path(str(path))
        model.opt.timestep = rows[0]["dt"]
        model.dof_damping[:] += [0.5, 2.]
        direct = compare("link-frame tensor URDF")
        assert max(direct) < 1e-8
    assert max(matched) < 1e-8
    if max(raw) >= 1e-8:
        print("DIRECT_IMPORT_MISMATCH: use link-frame tensor for MuJoCo 3.3.1")


if __name__ == "__main__":
    audit(sys.argv[1])
