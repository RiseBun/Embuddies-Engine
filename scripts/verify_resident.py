"""Verify transaction semantics and paired throughput of GPU tracking."""
import argparse
import json
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter

import numpy as np
import torch
from embuddies.robot import chain
from embuddies.contact import ContactReach
from embuddies.dynamics import CudaReach
from embuddies.tensor_reach import TensorReach


def pair(paths, contacts):
    return (ContactReach(paths,cuda=True) if contacts else CudaReach(paths),
            TensorReach(paths,contacts=contacts))


def audit(paths, contacts):
    old, new = pair(paths,contacts)
    n=len(paths)
    rng=np.random.default_rng(547)
    values=lambda: rng.uniform(-.7,.7,(n,3)).astype("f")
    goals=values()
    peak=0.
    try:
        expected=old.reset(goals)
        first=new.reset(goals)
        frozen=first.clone()
        np.testing.assert_array_equal(expected, first.cpu().numpy())
        stream=torch.cuda.Stream()
        for t in range(12):
            actions=values()
            if t==3:
                previous=new.stats()
                for bad in [np.nan,1.01,np.inf]:
                    invalid=actions.copy()
                    invalid[-1,0]=bad
                    for fn in [new.step,new.reset]:
                        try:
                            fn(invalid)
                        except RuntimeError as exc:
                            assert "rejected normalized" in str(exc)
                        else:
                            raise AssertionError("accepted invalid batch")
                for key in ("steps","resets"):
                    assert new.stats()[key]==previous[key]
            x,r,ok=old.step(actions)
            with torch.cuda.stream(stream if t%2 else torch.cuda.default_stream()):
                a,b,c=new.step(torch.tensor(actions,device="cuda"))
                state,reward,done=a.cpu().numpy(),b.cpu().numpy(),c.cpu().numpy()
            np.testing.assert_allclose(x,state,rtol=0,atol=1e-6)
            np.testing.assert_allclose(r,reward,rtol=0,atol=1e-6)
            np.testing.assert_array_equal(ok,done)
            peak=max(peak,float(np.max(abs(state-x))))
        torch.testing.assert_close(first,frozen,rtol=0,atol=0)
        mask=torch.arange(n,device="cuda")%2==0
        partial=new.reset(-goals,mask=mask)
        torch.testing.assert_close(partial[~mask],a[~mask],rtol=0,atol=0)
        fresh=new.reset(-goals)
        torch.testing.assert_close(partial[mask],fresh[mask],rtol=0,atol=0)
        assert new.stats()["status_bytes"]==4*(12+6+3)
        return dict(worlds=n,contacts=contacts,peak_state_delta=peak,stats=new.stats())
    finally:
        old.close()
        new.close()


def benchmark(paths,contacts,rounds):
    old,new=pair(paths,contacts)
    n=len(paths)
    device=torch.device("cuda")
    gen=torch.Generator(device=device).manual_seed(93)
    actions=torch.rand((rounds,n,3),generator=gen,device=device)*1.6-.8
    goals=np.random.default_rng(39).uniform(-.7,.7,(n,3)).astype("f")
    def block(env,host):
        env.reset(goals)
        torch.cuda.synchronize()
        t=perf_counter()
        for action in actions:
            if host:
                x,r,_=env.step(action.cpu().numpy())
                x,r=torch.as_tensor(x,device=device),torch.as_tensor(r,device=device)
            else:
                x,r,_=env.step(action)
        torch.cuda.synchronize()
        return perf_counter()-t,x,r
    try:
        samples=[[],[]]
        for run in range(6):
            result={}
            for k in ([0,1] if run%2==0 else [1,0]):
                seconds,x,r=block((old,new)[k],k==0)
                result[k]=(x,r)
                if run:
                    samples[k].append(seconds)
            for a,b in zip(result[0],result[1]):
                torch.testing.assert_close(a,b,rtol=0,atol=1e-6)
        before,after=map(median,samples)
        return dict(worlds=n,contacts=contacts,controls=rounds,substeps=10,
                    host_world_controls_s=n*rounds/before,resident_world_controls_s=n*rounds/after,
                    speedup=before/after,samples_s=samples)
    finally:
        old.close()
        new.close()


def run(output):
    with tempfile.TemporaryDirectory() as folder:
        paths=[]
        for i,length in enumerate([.13,.16,.18]):
            scene=chain(3,length)
            path=Path(folder)/f"chain{i}.json"
            path.write_text(json.dumps(scene))
            paths.append(path)
        scene=chain(3)
        scene["bodies"].extend([
            dict(id="floor",pos=[0,0,-.025],parts=[
                dict(id="base",kind="box",size=[1.,1.,.05])]),
            dict(id="box",pos=[.1,0,.04],joint=dict(type="free"),parts=[
                dict(id="prop",kind="box",size=[.05]*3,density=600)])])
        contact=Path(folder)/"contact.json"
        contact.write_text(json.dumps(scene))
        checks=[audit(paths*7,False),audit([contact]*17,True)]
        rates=[benchmark((paths*((n+2)//3))[:n],False,16) for n in (256,4096)]
        rates.append(benchmark([contact]*128,True,8))
        result=dict(torch=torch.__version__,device=torch.cuda.get_device_name(),
                    checks=checks,measurements=rates)
        output.write_text(json.dumps(result,indent=2,allow_nan=False))
        print("RESIDENT_OK",result["device"],[(q["worlds"],round(q["speedup"],2)) for q in rates])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    run(cli.parse_args().output)
