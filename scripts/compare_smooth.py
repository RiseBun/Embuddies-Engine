"""Stage-level official XML comparisons. Does not simulate these models."""
from pathlib import Path
import gzip
import json
import sys
import mujoco as mj
import numpy as np
from compare_step import model_fields
from replay_step import compare


def samples(root):
    rng = np.random.default_rng(339)
    for path in sorted(root.rglob("*.xml")):
        name = path.relative_to(root).as_posix()
        try:
            m = mj.MjModel.from_xml_path(str(path))
        except ValueError as exc:
            print("skip", name, str(exc).splitlines()[0][:100])
            continue
        if not 0 < m.nv <= 512:
            print("skip", name, "nv/mocap/plugin/flex/flags", m.nv, m.nmocap, m.nplugin, m.nflex, m.opt.disableflags)
            continue
        d = mj.MjData(m)
        d.qvel[:] = rng.standard_normal(m.nv) * .1
        mj.mj_integratePos(m, d.qpos, rng.standard_normal(m.nv), .03)
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_crb(m, d)
        mj.mj_comVel(m, d)
        bias = np.empty(m.nv)
        mj.mj_rne(m, d, 0, bias)
        mass = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, mass, d.qM)
        point = rng.normal(size=3)
        body = int(m.dof_bodyid[-1])
        jac = np.zeros((3, m.nv))
        mj.mj_jac(m, d, jac, None, point, body)
        req = dict(op="smooth", model=model_fields(m, []), probe_body=body,
                   point=point.tolist(), qpos=d.qpos.tolist(), qvel=d.qvel.tolist())
        req["model"]["disable_gravity"] = bool(m.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_GRAVITY))
        # Freeze mocap at the initial pose for this single-state rigid-stage comparison.
        for i, index in enumerate(m.body_mocapid):
            if index >= 0:
                req["model"]["bodies"][i].update(pos=d.mocap_pos[index].tolist(),
                                                  quat=d.mocap_quat[index].tolist())
        ref = dict(xpos=d.xpos.tolist(), xquat=d.xquat.tolist(), jac=jac.T.tolist(),
                   mass=mass.tolist(), cdof=d.cdof.tolist(), bias=bias.tolist(),
                   com=d.subtree_com.tolist())
        print("smooth", name, m.nv)
        yield name, req, ref


if __name__ == "__main__":
    if mj.__version__ != "3.3.1":
        raise RuntimeError("requires MuJoCo 3.3.1")
    cases = list(samples(Path(sys.argv[2])))
    if len(sys.argv) > 3:
        with gzip.open(sys.argv[3], "wt") as f:
            json.dump(cases, f, allow_nan=False, separators=(",", ":"))
    compare(sys.argv[1], cases)
