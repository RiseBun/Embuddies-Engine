"""Compare imported SI joint coordinates, Cartesian Jacobians and efforts to MuJoCo."""
import argparse
from pathlib import Path
import json
import numpy as np
import mujoco as mj
from .arm_import import import_arm
from .dynamics import Dynamics
from .contact import ContactWorld


def audit(xml):
    scene=import_arm(xml)
    dyn=Dynamics(scene)
    m=mj.MjModel.from_xml_path(str(xml))
    d=mj.MjData(m)
    rng=np.random.default_rng(182)
    home=np.array(scene["task"]["goal"])
    errors=[]
    for _ in range(32):
        q=rng.uniform(*m.jnt_range.T)
        v,a=rng.normal(size=(2,m.nv))
        q[-1],v[-1],a[-1]=q[-2],v[-2],a[-2]
        d.qpos[:],d.qvel[:]=q,v
        mj.mj_forward(m,d)
        tau=np.empty(m.nv)
        mj.mj_mulM(m,d,tau,a)
        tau+=d.qfrc_bias
        for link in dyn.names:
            point=rng.uniform(-.05,.05,3)
            ref=d.body(link)
            x=ref.xpos+ref.xmat.reshape(3,3)@point
            jac=np.empty((6,m.nv))
            mj.mj_jac(m,d,jac[:3],jac[3:],x,ref.id)
            out=dyn.evaluate(link,q,v,a,point)
            errors.append([np.max(abs(out["position"]-x)),
                           np.max(abs(out["rotation"]-ref.xmat.reshape(3,3))),
                           np.max(abs(out["jacobian"]-jac)),np.max(abs(out["effort"]-tau))])
    peak=np.max(errors,axis=0)
    mj.mj_resetDataKeyframe(m,d,0)
    sim=ContactWorld(scene)
    traj=[]
    for t in range(500):
        ctrl=home.copy()
        ctrl[:7]+=.04*np.sin(.01*t)*np.array([1,-1,1,-1,1,-1,1])
        ctrl[-2:]=.025
        d.ctrl[:7]=ctrl[:7]
        d.ctrl[7]=ctrl[7]*255/.04
        mj.mj_step(m,d)
        obs=sim.step([ctrl])[0]
        traj.append(abs(d.qpos-obs["qpos"]))
    result=dict(samples=len(errors),peak_position_m=peak[0],peak_rotation=peak[1],
                peak_jacobian=peak[2],peak_effort=peak[3],steps=len(traj),
                peak_arm_rad=float(np.max(np.array(traj)[:,:7])),
                peak_finger_m=float(np.max(np.array(traj)[:,7:])))
    print(json.dumps(result))
    if not (np.all(peak<[1e-9,1e-9,1e-9,1e-5]) and
            result["peak_arm_rad"]<1e-5 and result["peak_finger_m"]<2e-4):
        raise ValueError("Panda reference tolerance exceeded")
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("xml",type=Path)
    audit(cli.parse_args().xml)
