"""Random primitive assemblies vs MuJoCo 3.3.1. Use with the standalone wheel."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from embuddies.dynamics import properties


def trial(rng, count):
    root = ET.Element("mujoco")
    ET.SubElement(root,"compiler",inertiafromgeom="true",balanceinertia="false")
    world = ET.SubElement(root,"worldbody")
    body = ET.SubElement(world,"body",name="sample")
    ET.SubElement(body,"freejoint")
    parts = []
    def fmt(a):
        return " ".join(map(str,a))
    for _ in range(count):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        kind = str(rng.choice(["box","sphere","cylinder"]))
        d = rng.uniform(.006,.1,3)
        part = dict(kind=kind,pos=rng.uniform(-.2,.2,3),quat=q,
                    scale=float(rng.uniform(.4,1.9)),density=float(rng.uniform(180,7800)))
        if kind=="box":
            part["size"]=2*d
        else:
            part["radius"]=d[0]
            if kind=="cylinder":
                part["height"]=2*d[1]
                d=d[:2]
            else:
                d=d[:1]
        parts.append(part)
        ET.SubElement(body,"geom",type=kind,size=fmt(d*part["scale"]),
                      density=str(part["density"]),quat=fmt(q),pos=fmt(part["pos"]))
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    # A body's principal axes can differ by an arbitrary rotation in a
    # repeated eigenspace. Compare the reconstructed tensor, not quaternion.
    rot=np.empty(9)
    mj.mju_quat2Mat(rot,m.body_iquat[1])
    r=rot.reshape((3,3))
    expected=r@np.diag(m.body_inertia[1])@r.T
    mass,center,t=properties(parts)
    return [abs(mass-m.body_mass[1])/mass, np.linalg.norm(center-m.body_ipos[1]),
            np.linalg.norm(expected-t)/np.linalg.norm(t)]


if __name__=="__main__":
    assert mj.__version__=="3.3.1"
    rng=np.random.default_rng(17329)
    rows=np.array([trial(rng,n) for n in (1,2,4,8) for _ in range(64)])
    print("mass reference",len(rows),rows.max(axis=0))
    Path(sys.argv[1]).write_text(json.dumps(dict(version=mj.__version__,seed=17329,
        fields=["mass_relative","com_m","inertia_relative_frobenius"],rows=rows.tolist()),
        allow_nan=False))
    assert np.isfinite(rows).all()
    assert (rows.max(axis=0) < [1e-12,1e-12,1e-5]).all()
