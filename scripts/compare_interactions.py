"""Differential tests of supported joint transmissions, constraints and contacts."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
import mujoco as mj
from compare_step import model_fields
from replay_step import compare


def fields(m):
    model = model_fields(m, [])
    rules, drives = [], []
    for i, kind in enumerate(m.eq_type):
        a, b = int(m.eq_obj1id[i]), int(m.eq_obj2id[i])
        r = m.eq_data[i]
        if kind == mj.mjtEq.mjEQ_JOINT:
            weight = m.dof_invweight0[m.jnt_dofadr[a]]
            if b >= 0:
                weight += m.dof_invweight0[m.jnt_dofadr[b]]
            rule = dict(joint=dict(a=a, b=b if b >= 0 else None, poly=r[:5].tolist(), weight=weight))
        elif kind == mj.mjtEq.mjEQ_CONNECT:
            rule = dict(connect=dict(a=a, b=b, pa=r[:3].tolist(), pb=r[3:6].tolist()))
        elif kind == mj.mjtEq.mjEQ_WELD:
            rule = dict(weld=dict(a=a, b=b, pa=r[3:6].tolist(), pb=r[:3].tolist(),
                                  relative=r[6:10].tolist(), torque=r[10],
                                  spin_weight=m.body_invweight0[[a, b], 1].sum()))
        else:
            raise ValueError("unsupported equality")
        rules.append(dict(kind=rule, solref=m.eq_solref[i].tolist(), solimp=m.eq_solimp[i].tolist()))
    for i in np.flatnonzero(m.jnt_limited):
        limit = dict(joint=int(i), range=m.jnt_range[i].tolist(), margin=m.jnt_margin[i],
                     weight=m.dof_invweight0[m.jnt_dofadr[i]])
        rules.append(dict(kind=dict(limit=limit), solref=m.jnt_solref[i].tolist(),
                          solimp=m.jnt_solimp[i].tolist()))
    for i in range(m.nu):
        drives.append(dict(joint=int(m.actuator_trnid[i, 0]), gear=m.actuator_gear[i, 0],
                           gain=m.actuator_gainprm[i, :3].tolist(),
                           bias=m.actuator_biasprm[i, :3].tolist(),
                           control=m.actuator_ctrlrange[i].tolist() if m.actuator_ctrllimited[i] else None,
                           force=m.actuator_forcerange[i].tolist() if m.actuator_forcelimited[i] else None,
                           dynamics=int(m.actuator_dyntype[i]), tau=m.actuator_dynprm[i, 0],
                           early=bool(m.actuator_actearly[i]),
                           activation=m.actuator_actrange[i].tolist() if m.actuator_actlimited[i] else None))
    model.update(rules=rules, drives=drives)
    return model


def primitive(m):
    g = mj.mjtGeom
    plane = m.geom_type[0] == g.mjGEOM_PLANE
    if m.geom_type[1] == g.mjGEOM_MESH:
        def vertices(i):
            mesh = m.geom_dataid[i]
            start = m.mesh_vertadr[mesh]
            return m.mesh_vert[start:start + m.mesh_vertnum[mesh]].astype(float)
        other = None
        if not plane:
            mat = np.empty(9)
            mj.mju_quat2Mat(mat, m.geom_quat[0])
            other = (vertices(0) @ mat.reshape(3, 3).T).tolist()
        shape = dict(hull=dict(vertices=vertices(1).tolist(), other=other, radius=m.geom_rbound[1]))
    else:
        kind = {g.mjGEOM_BOX: "box", g.mjGEOM_CAPSULE: "capsule", g.mjGEOM_CYLINDER: "cylinder"}[m.geom_type[1]]
        shape = {kind: dict(extent=m.geom_size[1].tolist()) if kind == "box" else dict(half=m.geom_size[1, 1])}
    return dict(a=int(m.geom_bodyid[0]), b=int(m.geom_bodyid[1]), pa=m.geom_pos[0].tolist(),
                pb=m.geom_pos[1].tolist(), orientation=m.geom_quat[1].tolist(), shape=shape,
                normal=[0, 0, 1] if plane else None, ra=0 if plane else m.geom_size[0, 0],
                rb=m.geom_size[1, 0], solref=m.geom_solref[0].tolist(), solimp=m.geom_solimp[0].tolist(),
                impratio=m.opt.impratio, friction=m.geom_friction[0, 0] if m.geom_condim[0] == 3 else None)


def sample(xml, mode, seed, collision=False, steps=96, solver="pgs", elliptic=False):
    m = mj.MjModel.from_xml_string(xml)
    m.opt.integrator = mode
    m.opt.timestep = .001
    m.opt.tolerance = 1e-14
    m.opt.iterations = 300
    m.opt.cone = int(elliptic)
    d = mj.MjData(m)
    spec = fields(m)
    spec.update(solver=solver, elliptic=elliptic)
    rng = np.random.default_rng(seed)
    if collision:
        spec["pairs"].append(primitive(m))
    else:
        mj.mj_integratePos(m, d.qpos, rng.standard_normal(m.nv), .03)
    d.qvel[:] = rng.normal(0, .1, m.nv)
    d.act[:] = rng.uniform(-.1, .1, m.na)
    forces = rng.uniform(-.25, .25, (steps, m.nv))
    controls = rng.uniform(-1., 1., (steps, m.nu))
    req = dict(op="step", model=spec, qpos=d.qpos.tolist(), qvel=d.qvel.tolist(), act=d.act.tolist(),
               forces=forces.tolist(), controls=controls.tolist())
    d.ctrl[:] = controls[0]
    d.qfrc_applied[:] = forces[0]
    mj.mj_forward(m, d)
    if collision and not d.ncon:
        raise ValueError("no initial contacts")
    ref = dict(sensors=[], acc=d.qacc.tolist(), actuator=d.qfrc_actuator.tolist(), drive_force=d.actuator_force.tolist(),
               contacts=d.ncon, constraint=d.qfrc_constraint.tolist(), states=[], activations=[])
    for force, ctrl in zip(forces, controls):
        d.ctrl[:] = ctrl
        d.qfrc_applied[:] = force
        mj.mj_step(m, d)
        if m.nsensordata:
            ref["sensors"].append(d.sensordata.tolist())
        ref["states"].append([d.time, d.qpos.tolist(), d.qvel.tolist()])
        if m.na:
            ref["activations"].append(d.act.tolist())
    return req, ref


def fixtures():
    xml = (Path(__file__).resolve().parents[1] / "examples/core2-servo.xml").read_text()
    for mode, integrator in enumerate(("Euler", "RK4", "implicit", "implicitfast")):
        text = xml.replace("implicitfast", integrator).replace("0.002", "0.001")
        req, ref = sample(text, mode, 87, steps=256)
        del req["model"]
        req["xml"] = text
        yield "native-xml-" + integrator, req, ref
    for plane in (True, False):
        base = '<geom type="plane" size="1 1 .1"/>' if plane else '<geom type="mesh" mesh="solid"/>'
        # A nonparallel face/vertex pair avoids a nonunique witness on parallel faces.
        verts = " ".join(str(x) for x in [-.1, -.1, -.1, .1, -.1, -.1, 0, .1, -.1, 0, 0, .1])
        for mode in range(4):
            xml = f"""<mujoco><asset><mesh name="solid" vertex="{verts}"/></asset>
            <default><geom condim="1"/></default><worldbody>{base}
            <body pos="0 0 {(.099 if plane else .199)}"><freejoint/>
            <geom type="mesh" mesh="solid" mass="1" euler="{180 if plane else 0} 0 13"/>
            </body></worldbody></mujoco>"""
            yield f"hull-{mode}-{plane}", *sample(xml, mode, 310 + mode, True, 32)

    two = """<mujoco><compiler angle="radian"/><worldbody>
    <body name="a"><joint name="x" type="slide" axis="1 0 0" damping=".2" {limit}/>
    <geom size=".1" mass="1.3"/></body>
    <body name="b" pos="0 0 1"><joint name="y" armature=".3"/>
    <geom size=".1" mass=".7"/></body></worldbody>{eq}<actuator>{drive}</actuator></mujoco>"""
    coupling = '<equality><joint joint1="x" joint2="y" polycoef=".02 -.7 .3 .2 .15"/></equality>'
    motors = """<motor joint="x" gear="-1.3" ctrlrange="-.4 .4" forcerange="-.35 .35"/>
    <position joint="x" kp="15" kv="2" gear=".8"/><velocity joint="y" kv="3"/>"""
    for mode in range(4):
        for index, (e, limit) in enumerate([("", ""), (coupling, ""), (coupling, 'range=".05 .25" margin=".003"')]):
            xml = two.format(eq=e, limit=limit, drive=motors)
            yield f"servo-{index}-{mode}", *sample(xml, mode, 23)
        for dyn in ("integrator", "filter", "filterexact"):
            drive = f"""<general joint="y" gear="1.7" dyntype="{dyn}" dynprm=".03" actrange="-.2 .2"
            actearly="true" gaintype="affine" gainprm="2 .1 .3" biastype="affine" biasprm=".3 -2 0"/>"""
            yield f"{dyn}-{mode}", *sample(two.format(eq="", limit="", drive=drive), mode, 71)
        for eq in ('connect anchor=".02 .01 .1"', 'weld torquescale=".7"'):
            xml = f"""<mujoco><worldbody><body name="a"><freejoint/><geom size=".09" mass=".8"/></body>
            <body name="b" pos="0 0 .4" euler="10 30 0"><freejoint/><geom size=".1" mass="1.5"/></body>
            </worldbody><equality><{eq} body1="a" body2="b"/></equality></mujoco>"""
            yield f"{eq[:4]}-{mode}", *sample(xml, mode, 49)
        for solver in ("cg", "newton"):
            yield f"{solver}-coupled-{mode}", *sample(xml, mode, 52, solver=solver)
        for base in ("plane", "sphere"):
            for kind, size, h, angle in [("box", ".09 .04 .07", .07, 0),
                                         ("capsule", ".05 .12", .05, 90),
                                         ("cylinder", ".06 .13", .13, 0)]:
                if base == "sphere" and kind == "cylinder":
                    continue
                first = '<geom type="plane" size="1 1 .1"/>' if base == "plane" else '<geom size=".08"/>'
                z = h - .0007 + (.08 if base == "sphere" else 0)
                for dim in (1, 3):
                    xml = f"""<mujoco><default><geom condim="{dim}" friction=".7"/></default>
                    <worldbody>{first}<body pos="0 0 {z}"><freejoint/>
                    <geom type="{kind}" size="{size}" mass="1" euler="0 {angle} 0"/></body></worldbody></mujoco>"""
                    if dim == 3 and mode == 0:
                        for solver in ("cg", "newton"):
                            for cone in (True, False):
                                yield f"{base}-{kind}-{solver}-{cone}", *sample(
                                    xml, mode, 81, True, 32, solver, cone)
                    yield f"{base}-{kind}-{dim}-{mode}", *sample(xml, mode, 45, True)


if __name__ == "__main__":
    if mj.__version__ != "3.3.1":
        raise RuntimeError("requires MuJoCo 3.3.1")
    cases = list(fixtures())
    if len(sys.argv) > 2:
        with gzip.open(sys.argv[2], "wt") as f:
            json.dump(cases, f, allow_nan=False, separators=(",", ":"))
    compare(sys.argv[1], cases)
