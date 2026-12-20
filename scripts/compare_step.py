"""Differential test for the compiled-array subset of Core 2.0."""
import argparse
import gzip
import json
import subprocess
import mujoco as mj
import numpy as np


def model_fields(m, pairs):
    bodies = [dict(parent=int(m.body_parentid[i]), pos=m.body_pos[i].tolist(),
                   quat=m.body_quat[i].tolist(), ipos=m.body_ipos[i].tolist(),
                   iquat=m.body_iquat[i].tolist(), mass=m.body_mass[i],
                   inertia=m.body_inertia[i].tolist(), invweight=m.body_invweight0[i, 0])
              for i in range(m.nbody)]
    joints = [dict(body=int(m.jnt_bodyid[i]), kind=int(m.jnt_type[i]),
                   pos=m.jnt_pos[i].tolist(), axis=m.jnt_axis[i].tolist(),
                   stiffness=m.jnt_stiffness[i]) for i in range(m.njnt)]
    return dict(bodies=bodies, joints=joints, qpos0=m.qpos0.tolist(),
                spring=m.qpos_spring.tolist(), armature=m.dof_armature.tolist(),
                damping=m.dof_damping.tolist(), gravity=m.opt.gravity.tolist(),
                dt=m.opt.timestep, integrator=int(m.opt.integrator), pairs=pairs)


def fixture(xml, mode, seed, steps, contact):
    rng = np.random.default_rng(seed)
    m = mj.MjModel.from_xml_string(xml)
    m.opt.integrator = mode
    m.opt.tolerance = 1e-14
    m.opt.iterations = 200
    m.opt.timestep = rng.uniform(.0004, .0015)
    m.opt.gravity[:] = rng.uniform(-1, 1, 3) + [0, 0, -9]
    d = mj.MjData(m)
    if not contact:
        mj.mj_integratePos(m, d.qpos, rng.normal(size=m.nv), .4)
    d.qvel[:] = rng.normal(size=m.nv) * .3
    forces = rng.uniform(-.1, .1, (steps, m.nv))
    d.qfrc_applied[:] = forces[0]
    mj.mj_forward(m, d)
    pairs = []
    if contact:
        plane = m.geom_type[0] == mj.mjtGeom.mjGEOM_PLANE
        assert d.ncon == 1
        pairs.append(dict(a=int(m.geom_bodyid[0]), b=int(m.geom_bodyid[1]),
                          pa=m.geom_pos[0].tolist(), pb=m.geom_pos[1].tolist(),
                          normal=[0, 0, 1] if plane else None,
                          ra=0. if plane else m.geom_size[0, 0], rb=m.geom_size[1, 0],
                          solref=m.geom_solref[0].tolist(), solimp=m.geom_solimp[0].tolist(),
                          impratio=m.opt.impratio,
                          friction=m.geom_friction[0, 0] if m.geom_condim[0] == 3 else None))
    req = dict(op="step", model=model_fields(m, pairs), qpos=d.qpos.tolist(),
               qvel=d.qvel.tolist(), forces=forces.tolist())
    mass = np.empty((m.nv, m.nv))
    mj.mj_fullM(m, mass, d.qM)
    ref = dict(xpos=d.xpos.tolist(), xquat=d.xquat.tolist(), com=d.subtree_com.tolist(),
               mass=mass.tolist(), cdof=d.cdof.tolist(), bias=d.qfrc_bias.tolist(),
               passive=d.qfrc_passive.tolist(), acc=d.qacc.tolist(), contacts=d.ncon,
               constraint=d.qfrc_constraint.tolist(), states=[])
    for force in forces:
        d.qfrc_applied[:] = force
        mj.mj_step(m, d)
        ref["states"].append([d.time, d.qpos.tolist(), d.qvel.tolist()])
    return req, ref


def fixtures():
    mixed = """<mujoco><default><joint damping=".17" armature=".02" stiffness=".34"/>
    <geom contype="0" conaffinity="0" type="box" size=".09 .05 .12" mass="1.2"
    pos=".05 .03 -.13" euler="13 9 -30"/></default><worldbody>
    <body pos=".5 .2 1"><joint type="free"/><geom/>
      <body pos="0 0 -.2" euler="17 2 -10"><joint type="ball" pos=".03 .01 .02"/><geom/>
      <body pos=".04 .12 .2"><joint type="slide" axis="1 2 3" ref=".1"/>
      <joint type="hinge" axis="1 -3 2" ref="11" pos=".03 .02 0"/><geom/></body></body>
      <body pos=".12 0 0"><joint axis="0 1 2"/><geom/></body></body>
    <body pos="0 1 .5"><joint/><geom/><body pos="0 0 .3"><geom/></body></body>
    </worldbody></mujoco>"""
    for mode in range(4):
        for seed in range(4):
            yield f"tree-{mode}-{seed}", *fixture(mixed, mode, seed, 128, False)
        for plane in (True, False):
            for dim in (1, 3):
                base = '<geom type="plane" size="1 1 .1"/>' if plane else '<body><freejoint/><geom/></body>'
                z = .0994 if plane else .1994
                xml = f"""<mujoco><default><geom size=".1" mass=".8" friction=".62" condim="{dim}"/>
                </default><worldbody>{base}<body pos="0 0 {z}"><freejoint/><geom/></body></worldbody></mujoco>"""
                yield f"contact-{mode}-{plane}-{dim}", *fixture(xml, mode, dim, 128, True)


if __name__ == "__main__":
    from replay_step import compare
    p = argparse.ArgumentParser()
    p.add_argument("exe")
    p.add_argument("--export")
    args = p.parse_args()
    if mj.__version__ != "3.3.1":
        raise RuntimeError("requires MuJoCo 3.3.1")
    cases = list(fixtures())
    if args.export:
        with gzip.open(args.export, "wt") as f:
            json.dump(cases, f, separators=(",", ":"), allow_nan=False)
    compare(args.exe, cases)
