"""Import fixed-base joint trees from a deliberately limited MJCF dialect.
The result is standalone Engine JSON. No MuJoCo runtime or mesh paths remain.
"""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
from ._native import compose_pose

IDENTITY = [1.,0.,0.,0.]
ZERO = [0.,0.,0.]



def vec(text):
    return np.array([float(x) for x in text.split()])


def rotation(a):
    if set(a).intersection(("axisangle","xyaxes","zaxis","euler")):
        raise ValueError("use quaternion frames")
    q=vec(a.get("quat","1 0 0 0"))
    norm=np.linalg.norm(q)
    if q.shape!=(4,) or not np.isfinite(norm) or norm<1e-12:
        raise ValueError("invalid quaternion frame")
    return (q/norm).tolist()


def frame(p,r,a):
    pos,q=compose_pose(p,r,vec(a.get("pos","0 0 0")),rotation(a))
    return np.array(pos),q


def combine(pieces):
    m=sum(x[0] for x in pieces)
    c=sum(m*p for m,p,_ in pieces)/m
    I=sum(t+w*((d@d)*np.eye(3)-np.outer(d,d))
          for w,p,t in pieces for d in [p-c])
    return dict(mass=m,com=c.tolist(),tensor=I.tolist())


def import_arm(path, *, visuals=None):
    """Trusted local files only. Joint actions use SI position targets."""
    from ._native import decode_mesh
    path=Path(path).resolve()
    root=ET.parse(path).getroot()
    compiler=root.find("compiler")
    if compiler is None or compiler.get("angle")!="radian" or root.findall(".//include"):
        raise ValueError("expected a self-contained radian arm")
    meshes={m.get("name",Path(m.get("file")).stem):m for m in root.findall("asset/mesh")}
    materials={m.get("name"):m for m in root.findall("asset/material")}
    def source(a):
        asset=meshes[a["mesh"]]
        file=(path.parent/compiler.get("meshdir","")/asset.get("file")).resolve()
        if not file.is_relative_to(path.parent) or file.suffix.lower() not in (".stl",".obj"):
            raise ValueError("expected local STL or OBJ")
        if file.stat().st_size>32*1024*1024:
            raise ValueError("mesh exceeds 32 MiB")
        return file.read_bytes(),file.suffix[1:].lower(),vec(asset.get("scale","1 1 1")).tolist()
    defaults={}
    def register(d,parent):
        values={k:dict(v) for k,v in parent.items()}
        for tag in ("joint","geom","general"):
            node=d.find(tag)
            if node is not None:
                values.setdefault(tag,{}).update(node.attrib)
        defaults[d.get("class","")]=values
        for child in d.findall("default"):
            register(child,values)
    for d in root.findall("default"):
        register(d,{})
    def attrs(node,cls=""):
        return {**defaults.get(node.get("class",cls),{}).get(node.tag,{}),**node.attrib}
    actuators={}
    tendons={n.attrib["name"]:n for n in root.findall("tendon/fixed")}
    pairs={}
    for eq in root.findall("equality/*"):
        if eq.tag!="joint" or "polycoef" in eq.attrib:
            raise ValueError("only unit-ratio finger pairs are supported")
        pairs[eq.attrib["joint2"]]=eq.attrib["joint1"]
    for motor in root.findall("actuator/*"):
        a=attrs(motor)
        if motor.tag!="general" or a.get("biastype")!="affine" or a.get("dyntype","none")!="none":
            raise ValueError("expected affine position motors")
        bias,kp,kd=vec(a["biasprm"])[:3]
        lower,upper=vec(a["forcerange"])
        if bias!=0 or lower!=-upper or kp>=0 or kd>0:
            raise ValueError("unsupported motor response")
        if "tendon" in a:
            js=tendons[a["tendon"]].findall("joint")
            if len(js)!=2 or any(float(j.get("coef"))!=.5 for j in js) or pairs.get(js[1].get("joint"))!=js[0].get("joint"):
                raise ValueError("expected equal split and coupled slides")
            for j in js:
                actuators[j.get("joint")]=dict(kp=-kp/2,kd=-kd/2,effort=upper/2)
        else:
            if float(a["gainprm"].split()[0])!=-kp:
                raise ValueError("non-unit position gain")
            actuators[a["joint"]]=dict(kp=-kp,kd=-kd,effort=upper)
    keys=root.find("keyframe/key[@name='home']")
    home=[] if keys is None else vec(keys.attrib["qpos"]).tolist()
    bodies=[]; names={}; tensors={}; owners={}
    def visit(node,parent,p,r,cls):
        name=node.attrib["name"]
        cls=node.get("childclass",cls)
        p,r=frame(p,r,node.attrib)
        js=node.findall("joint")
        if node.find("freejoint") is not None or len(js)>1:
            raise ValueError("one hinge or slide per moving frame")
        body=parent
        if js or parent is None:
            body=dict(id=name,parts=[])
            if js:
                j=attrs(js[0],cls)
                joint=j["name"]
                if np.any(vec(j.get("pos","0 0 0"))) or float(j.get("ref",0)) or j.get("type","hinge") not in ("slide","hinge"):
                    raise ValueError("expected local origin joint")
                drive=dict(type=j.get("type","hinge"),axis=vec(j["axis"]).tolist(),
                           range=vec(j["range"]).tolist(),armature=float(j.get("armature",0)),
                           damping=float(j.get("damping",0)),home=home[len(names)] if home else 0.,
                           **actuators[joint])
                if joint in pairs:
                    drive["coupled"]=names[pairs[joint]]
                names[joint]=name
                body.update(joint=drive,pos=p.tolist(),quat=r)
                if parent is not None:
                    body["parent"]=parent["id"]
                p,r=np.zeros(3),IDENTITY
            tensors[name]=[]
            bodies.append(body)
        owners[name]=body
        inertia=node.find("inertial")
        if inertia is None:
            raise ValueError("explicit link inertia required")
        it=inertia.attrib
        c,orientation=frame(p,r,it)
        M=np.array([compose_pose(ZERO,orientation,axis,IDENTITY)[0] for axis in np.eye(3)]).T
        if "fullinertia" in it:
            x,y,z,a,b,d=vec(it["fullinertia"])
            I=np.array([[x,a,b],[a,y,d],[b,d,z]])
        else:
            I=np.diag(vec(it["diaginertia"]))
        tensors[body["id"]].append((float(it["mass"]),c,M@I@M.T))
        for idx,g in enumerate(node.findall("geom")):
            a=attrs(g,cls)
            if a.get("contype")=="0" and a.get("conaffinity")=="0":
                if visuals is not None and a.get("type")=="mesh":
                    pos,rot=frame(p,r,a)
                    data,fmt,scale=source(a)
                    mat=materials.get(a.get("material"),{})
                    rgb=vec(a.get("rgba",mat.get("rgba","0.7 0.72 0.75 1")))[:3].tolist()
                    visuals.append(dict(body=body["id"],name=f"{name}_visual{idx}",
                                        data=data,format=fmt,scale=scale,quat=rot,
                                        pos=pos.tolist(),color=rgb,finish="coat"))
                continue
            pos,rot=frame(p,r,a)
            part=dict(id=f"{name}_g{idx}",kind=a["type"],pos=pos.tolist(),quat=rot,
                      rgba=[.68,.71,.75,1.] if not js or drive["type"]=="hinge" else [.14,.16,.19,1.])
            if a["type"]=="mesh":
                vertices,faces=decode_mesh(*source(a),convex=True)
                part.update(vertices=vertices,faces=faces)
            elif a["type"]=="box":
                part["size"]=(2*vec(a["size"])).tolist()
            else:
                raise ValueError("only mesh and box collision shapes are supported")
            body["parts"].append(part)
        for child in node.findall("body"):
            visit(child,body,p,r,cls)
    for node in root.findall("worldbody/body"):
        visit(node,None,np.zeros(3),IDENTITY,"")
    for b in bodies:
        b["inertial"]=combine(tensors[b["id"]])
    for e in root.findall("contact/exclude"):
        b=owners[e.get("body1")]
        if "exclude_link" in b:
            raise ValueError("one exclusion per source link")
        b["exclude_link"]=owners[e.get("body2")]["id"]
    if not names or (home and len(home)!=len(names)):
        raise ValueError("missing joints or mismatched home")
    goal=[b["joint"]["home"] for b in bodies if "joint" in b]
    return dict(dt=float(root.find("option").get("timestep",.002)) if root.find("option") is not None else .002,
                bodies=bodies,task=dict(goal=goal),joint_map=names)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("xml")
    cli.add_argument("json")
    args=cli.parse_args()
    scene=import_arm(args.xml)
    with Path(args.json).open("x",encoding="utf8") as out:
        json.dump(scene,out,allow_nan=False)
