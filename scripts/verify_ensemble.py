"""Contact hypothesis sweep for the standalone CPU predictor. No hardware required."""
from contextlib import ExitStack
import json
import sys
from pathlib import Path

from embuddies import World
from embuddies.cuda_contact_audit import fixture


def sweep():
    # Eight alternative parameterizations of the same two-finger grasp.
    # Position commands in metres. The height metric uses privileged state.
    configs=[(mu,rho) for mu in (.1,.25,.5,.8) for rho in (400,1000)]
    grip=[.006+.003*k for k in range(8)]
    prefix=[[0.,.019,.019]]*200
    tails=[[[.0002*t,g,g] for t in range(1,401)] for g in grip]
    with ExitStack() as stack:
        def make(mu,rho):
            scene=fixture(mu)
            scene["bodies"][1]["parts"][0]["density"]=rho
            w=World.load(scene)
            stack.callback(w.close)
            return w
        worlds=[make(*c) for c in configs]
        decisions=[stack.enter_context(w.predict(prefix,tails,ttl=30)) for w in worlds]
        for _ in prefix:
            for d in decisions:
                d.step()
        rows=[d.results() for d in decisions]
        # Maximize worst-case terminal z, break sub-micrometre ties by peak impulse.
        def key(k):
            return (-round(min(row[k].qpos[5] for row in rows),6),
                    max(row[k].peak_impulse for row in rows),k)
        selected=min(range(len(grip)),key=key)
        for w,d,row in zip(worlds,decisions,rows):
            assert d.commit(selected).tick==201
            for action in tails[selected][1:]:
                final=w.step(action)
            expected=row[selected]
            assert (final.qpos,final.qvel,final.tick)==(expected.qpos,expected.qvel,expected.tick)
        control=make(0.,500)
        for action in prefix+tails[selected]:
            no_friction=control.step(action).qpos[5]
        assert no_friction<.15
        return dict(configs=configs,grip=grip,selected=selected,
                    height=[[o.qpos[5] for o in row] for row in rows],
                    peak_impulse=[[o.peak_impulse for o in row] for row in rows],
                    no_friction=no_friction)


if __name__=="__main__":
    data=sweep()
    Path(sys.argv[1]).write_text(json.dumps(data,indent=2))
    print("ENSEMBLE_OK",data["selected"],"min heights",
          [round(min(col),6) for col in zip(*data["height"])],data["no_friction"])
