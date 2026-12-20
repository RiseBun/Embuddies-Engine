"""High-speed servo tests against analytic stops. Each case uses one outer tick."""
import argparse
import math
import json
from pathlib import Path

from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import box


def fixture(mode, speed, angle, offset):
    c, s = math.cos(angle), math.sin(angle)
    quat = [math.cos(angle/2), 0., 0., math.sin(angle/2)]
    def p(x, y):
        return [x*c-y*s, x*s+y*c, 0.]
    hinge = mode.startswith("hinge")
    miss = mode.endswith("miss")
    coupled = mode == "paired"
    wall = box("wall", p(.1, offset) if hinge else p(0.,0.),
               [.06,.001,.04] if hinge else [.001,.04,.04])
    wall["parts"][0]["quat"] = quat
    inertia = dict(mass=.2, com=[0.]*3, tensor=[[.001,0.,0.],[0.,.001,0.],[0.,0.,.001]])
    if "hull" in mode:
        from embuddies._native import convex_hull
        part=wall["parts"][0]
        a,b,d=[v/2 for v in part.pop("size")]
        # Trapezoidal prism, with the flat near face wider than the far face.
        vertices,faces=convex_hull([[x,y,z] for x in (-a,a) for y in (-b,b)
                                    for z in (-d,d*(1-.25*(x/a+y/b)))])
        part.update(kind="mesh",vertices=vertices,faces=faces)
    links = [wall]
    for i in range(2 if coupled else 1):
        sign = 1 if i==0 else -1
        axis = [0.,0.,1.] if hinge else [sign,0.,0.]
        # The unconstrained servo kick is kp * 1 * dt / inertia.
        joint = dict(type="hinge" if hinge else "slide", axis=axis,
                     kp=speed*(10 if hinge else 200), damping=0.,range=[-1.,1.])
        if i:
            joint["coupled"]="jaw0"
        jaw = box("jaw"+str(i),p(0.,0.) if hinge else p(-offset*sign,.04 if miss else 0.),
                  [.006]*3,joint=joint,quat=quat,gravcomp=1.,inertial=inertia)
        if hinge:
            jaw["parts"]=[dict(id="tip",kind="sphere",radius=.003,
                               pos=[.1,0.,.07 if miss else 0.],density=500)]
        if mode=="cylinder":
            jaw["parts"]=[dict(id="pin",kind="cylinder",radius=.003,height=.008,density=500)]
        links.append(jaw)
    return dict(dt=.001, analytic_collisions=True, bodies=links)


def run(scene,cuda):
    w=ContactWorld(scene,count=8,workers=2,cuda=cuda)
    start=w.snapshot()
    ctrl=[[1.]*len(w.joints) for _ in range(8)]
    rows=w.step(ctrl)
    assert all(r==rows[0] for r in rows)
    w.restore(start)
    assert w.step(ctrl)==rows
    r=rows[0]
    assert r["tick"]==1
    return dict(device=w.device,q=r["qpos"],v=r["qvel"],hits=len(r["contacts"]))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--baseline",action="store_true")
    cli.add_argument("--cpu-only",action="store_true")
    args=cli.parse_args()
    rows=[]
    for mode in ["slide","hinge","paired","slide_miss","hinge_miss","slide_hull","hinge_hull","cylinder"]:
        hinge=mode.startswith("hinge")
        miss=mode.endswith("miss")
        for speed in (12.,40.,75.):
            for angle in (0.,.41,1.73,2.95):
                for frac in (.4,.65):
                    offset=speed*.001*frac
                    scene=fixture(mode,speed,angle,offset)
                    results=[run(scene,False)]
                    if not args.cpu_only:
                        results.append(run(scene,True))
                    def travel(q):
                        return .1*math.sin(q) if hinge else q
                    goal=travel(speed*.001*(10 if hinge else 1)) if miss else offset-.0035
                    err=max(abs(travel(q)-goal) for r in results for q in r["q"])
                    delta=max(abs(x-y) for x,y in zip(results[0]["q"],results[-1]["q"]))
                    ok=(err<1e-7 and delta<1e-8
                        and all(bool(r["hits"])!=miss for r in results)
                        and (miss or all(abs(v)<1e-5 for r in results for v in r["v"])))
                    rows.append(dict(mode=mode,speed=speed,angle=angle,offset=offset,
                                     goal=goal,err=err,delta=delta,ok=ok,results=results))
    args.output.write_text(json.dumps(rows,indent=2,allow_nan=False))
    bad=[r for r in rows if not r["ok"]]
    print("servo cases",len(rows),"failed",len(bad),bad[:1])
    if bad and not args.baseline:
        raise SystemExit(1)


if __name__=="__main__":
    main()
