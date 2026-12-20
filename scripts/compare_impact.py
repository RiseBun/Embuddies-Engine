"""Verify first contact using fine MuJoCo ticks. Pass the directory containing impact.json.
Only the first contact is measured, before reference impulses change velocity.
The position error budget is one discrete reference tick of travel.
"""
import mujoco as mj, json, math, sys
from pathlib import Path
path=Path(sys.argv[1])
assert mj.__version__=='3.3.1'
def vector(v):
    return ' '.join(map(str,v))
rows=json.loads((path/'impact.json').read_text())
out=[]
for row in rows:
    speed=row['speed']
    angle=row['angle']
    c,s=math.cos(angle),math.sin(angle)
    q=vector([math.cos(angle/2),0.,0.,math.sin(angle/2)])
    x=-speed*.0004
    y=.0125 if row['miss'] else 0.
    p=vector([x*c-y*s,x*s+y*c,y])
    shape='type="box" size=".003 .003 .003"' if row['kind']=='box' else 'type="sphere" size=".003"'
    more=''.join(f'<geom type="box" size=".005 .005 .005" pos="{i+1} 0 0"/>' for i in range(row['count']-2))
    model=mj.MjModel.from_xml_string(f"""<mujoco><option timestep="0.000001"/><worldbody>
    <geom type="box" size=".0005 .01 .01" quat="{q}"/>{more}
    <body pos="{p}" quat="{q}"><freejoint/><geom {shape}/></body>
    </worldbody></mujoco>""")
    d=mj.MjData(model)
    d.qvel[:3]=[c*speed,s*speed,0.]
    for k in range(1001):
        mj.mj_step1(model,d)
        if d.ncon or k==1000: break
        mj.mj_step2(model,d)
    hit=bool(d.ncon)
    pos=c*d.qpos[0]+s*d.qpos[1]
    err=abs(pos-row['expected'])
    assert hit!=row['miss'] and err<=speed*1e-6+1e-10, (row,k,err)
    out.append(dict(hit=hit,first_tick=k if hit else None,x=pos,dx_m=err))
(path/'reference.json').write_text(json.dumps(dict(version=mj.__version__,dt=1e-6,rows=out),indent=2))
print('MJ_CONTACT',len(out),sum(r['hit'] for r in out),max(r['dx_m'] for r in out))
