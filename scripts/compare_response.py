"""Per-tick vertical impact comparison. Reference and CUDA required."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from embuddies import _native
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import box
from embuddies.dynamics import local_mesh


def gate():
    # Move a compound plate laterally before a falling body reaches it.
    # The two branches have identical geometry, with different motor commands.
    plate = dict(id="gate",pos=[0,0,.16],gravcomp=1,
                 joint=dict(type="slide",axis=[1,0,0],range=[-.15,.15],
                            armature=.2,damping=100,kp=2400),
                 parts=[dict(id="ring",kind="difference",density=120,operands=[
                     dict(kind="box",size=[.36,.22,.03]),
                     dict(kind="cylinder",radius=.05,height=.1,sectors=48)])])
    ball = dict(id="ball",pos=[0,0,.48],joint=dict(type="free"),
                parts=[dict(id="sphere",kind="sphere",radius=.02)])
    scene=dict(dt=.001,bodies=[box("floor",[0,0,-.02],[1,1,.04]),plate,ball])
    part=plate["parts"][0]
    def text(x):return " ".join(str(v) for row in x for v in row)
    r=ET.Element("mujoco")
    add=ET.SubElement
    add(r,"compiler",inertiafromgeom="true")
    add(r,"option",timestep=".001")
    w=add(r,"worldbody")
    add(w,"geom",type="box",size=".5 .5 .02",pos="0 0 -.02",friction=".8 .005 .0001")
    a=add(r,"asset")
    b=add(w,"body",name="gate",pos="0 0 .16",gravcomp="1")
    add(b,"joint",name="motor",type="slide",axis="1 0 0",range="-.15 .15",armature=".2",damping="100")
    for i,(v,f) in enumerate(_native.convex_cells(local_mesh(part))):
        add(a,"mesh",name=f"piece{i}",vertex=text(v),face=text(f))
        add(b,"geom",type="mesh",mesh=f"piece{i}",density="120",friction=".7 .005 .0001")
    ball=add(w,"body",name="ball",pos="0 0 .48")
    add(ball,"freejoint")
    add(ball,"geom",type="sphere",size=".02",density="600",friction=".7 .005 .0001")
    add(add(r,"actuator"),"position",joint="motor",kp="2400")
    m=mj.MjModel.from_xml_string(ET.tostring(r,encoding="unicode"))
    return scene,m


def trial(scene, model, control, speed, surface, time=.02, ratio=1.):
    ticks=round(.512/scene['dt'])
    d=mj.MjData(model)
    d.ctrl[:]=control
    d.qvel[-4]=-speed
    ref=[]
    for _ in range(ticks):
        mj.mj_step(model,d)
        ref.append(float(d.qpos[-5]))
    out=dict(dt=scene['dt'],speed=speed,mass=float(model.body_mass[-1]),
             control=control,time=time,ratio=ratio,ref=ref,surface=surface)
    for key,response in [('hard',None),('spring',dict(stiffness=10000,damping=100)),
                         ('relax',dict(time_constant=time,damping_ratio=ratio))]:
        spec=dict(scene,contact_response=response)
        cpu=ContactWorld(spec)
        gpu=ContactWorld(spec,2,cuda=True)
        values=[]
        parity=0.
        for _ in range(ticks):
            z=cpu.step([control])[0]['bodies']['ball']['pos'][2]
            rows=gpu.step([control]*2)
            parity=max(parity,*(abs(z-r['bodies']['ball']['pos'][2]) for r in rows))
            values.append(z)
        delta=np.abs(np.subtract(values,ref))
        out[key]=dict(z=values,peak=float(delta.max()),rms=float(np.mean(delta**2)**.5),
                      penetration=max(0.,surface-min(values)),parity=parity)
        assert parity<1e-7 and np.isfinite(delta).all(),(key,parity)
    print(control,speed,scene['dt'],*[round(out[k]['peak']*1000,5) for k in ('hard','spring','relax')])
    return out


def main():
    scene,m=gate()
    rows=[trial(scene,m,[u],0.,z) for u,z in [(0.,.02),(.1,.195)]]
    for dt,speed,density,time,ratio in [(.001,1,300,.02,1),(.001,1,3000,.02,1),
                                       (.0005,2,850,.01,.8),(.002,.3,1200,.03,1.3)]:
        ball=dict(id='ball',joint=dict(type='free'),pos=[0,0,.11],velocity=[0,0,-speed],
                  parts=[dict(id='sphere',kind='sphere',radius=.02,density=density,friction=.8)])
        scene=dict(dt=dt,bodies=[box('floor',[0,0,-.02],[1,1,.04]),ball])
        m=mj.MjModel.from_xml_string(f"""<mujoco><option timestep="{dt}"/>
          <default><geom solref="{time} {ratio}" friction=".8"/></default>
          <worldbody><geom type="box" size=".5 .5 .02" pos="0 0 -.02"/>
          <body pos="0 0 .11"><freejoint/><geom size=".02" density="{density}"/></body>
          </worldbody></mujoco>""")
        rows.append(trial(scene,m,[],speed,.02,time,ratio))
    Path(sys.argv[1]).write_text(json.dumps(dict(version=mj.__version__,rows=rows),allow_nan=False))
    assert all(r['relax']['peak']<r['hard']['peak'] for r in rows)


if __name__=='__main__':
    main()
