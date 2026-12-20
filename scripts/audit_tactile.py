"""Verify CUDA-resident tactile feedback against full state downloads.

Run outside the checkout with the installed native CUDA wheel. No MJCF,
MuJoCo, Torch or Blender is required. Times include Python policy work.
"""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np

from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import fixture
from grip_disturbance import PADS, tactile_trigger


def audit(repeats, reference=None):
    forces = np.arange(-32,33,dtype=float)
    count = len(forces)
    world = ContactWorld(fixture(.8),count,cuda=True)
    for i in range(51):
        world.step([[i*.002,.019,.019]]*count,10 if i else 200,observe=False)
    start = world.snapshot()
    loads = [{"payload":[0,f,0,0,0,0]} for f in forces]
    horizon = 70

    def disturbances(k):
        return loads if k<10 else None

    def run(mode):
        world.restore(start)
        active = np.zeros(count,dtype=bool)
        reacted = np.full(count,-1)
        readings = []

        def command(k, pads):
            readings.append(pads)
            new = tactile_trigger(pads) & ~active
            reacted[new] = 5*k
            active[new] = True
            return [[.1,x,x] for x in np.where(active,.025,.019)]

        begin = perf_counter()
        if mode=="reflex":
            stats = world.tactile_reflex(PADS,[[.1,.019,.019]]*count,
                                         [[.1,.025,.025]]*count,horizon,5,
                                         wrenches=loads,window=(0,10))
            indices = np.asarray(stats.pop("trigger_indices"))
            reacted = np.where(indices<0,-1,indices*5)
        elif mode=="resident":
            stats = world.tactile_rollout(PADS,command,horizon,5,disturbances=disturbances)
        else:
            for k in range(horizon):
                world.step(command(k,world.sense(PADS)),5,
                           wrenches=disturbances(k),observe=False)
            stats = None
        elapsed = perf_counter()-begin
        return elapsed,stats,world.observe(),reacted,np.array(readings)

    _,_,expected,triggers,trace = run("full")
    if reference is not None:
        rows = [r for r in json.loads(reference.read_bytes())["runs"]["cuda"]
                if r["policy"]=="tactile"]
        assert len(rows)==count
        for i,r in enumerate(rows):
            assert r["force_N"]==forces[i] and r["trigger_ms"]==triggers[i]
            np.testing.assert_allclose(trace[:,i],r["pad_samples"],atol=1e-9,rtol=1e-10)
            np.testing.assert_allclose(expected[i]["bodies"]["payload"]["pos"],
                                       r["xyz"][-1],atol=1e-9,rtol=1e-10)
    peak = 0.
    results = dict(full=[],resident=[],reflex=[])
    for i in range(repeats+1):
        modes=list(results)
        for mode in modes[i%3:]+modes[:i%3]:
            elapsed,stats,state,times,samples = run(mode)
            if i:
                results[mode].append(elapsed)
            assert state==expected
            np.testing.assert_array_equal(times,triggers)
            if mode=="reflex":
                reflex=stats
                assert stats["trigger_download_bytes"]==count*8
                assert sum(stats.values())==world._batch.tracking_bytes[0]
                assert stats["state_download_bytes"]==world._batch.tracking_bytes[1]
                continue
            np.testing.assert_allclose(samples,trace,atol=1e-9,rtol=1e-10)
            peak = max(peak,float(abs(samples-trace).max()))
            if mode=='resident':
                transfer=stats
                assert stats["sensor_download_bytes"]==count*horizon*2*6*8
                assert sum(stats.values())==world._batch.tracking_bytes[0]
                assert stats["state_download_bytes"]==world._batch.tracking_bytes[1]
    old = transfer["state_download_bytes"]*horizon
    result = dict(device=world.device,worlds=count,horizon=horizon,steps_per_command=5,
                  full_download_bytes=old,resident_download_bytes=sum(transfer.values()),
                  reflex_download_bytes=sum(reflex.values()),
                  reflex_trigger_bytes=reflex["trigger_download_bytes"],
                  reflex_median_ratio=median(results["full"])/median(results["reflex"]),
                  **transfer,peak_sensor_delta=peak,raw_seconds=results,
                  median_ratio=median(results["full"])/median(results["resident"]),
                  command_trigger_ms=triggers.tolist(),reference_checked=reference is not None)
    print(result["device"],old,sum(transfer.values()),sum(reflex.values()),peak,
          result["median_ratio"],result["reflex_median_ratio"],flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--repeats",type=int,default=6)
    parser.add_argument("--reference",type=Path)
    args=parser.parse_args()
    if args.repeats<1:
        parser.error("expected positive repeats")
    args.output.write_text(json.dumps(audit(args.repeats,args.reference),allow_nan=False,indent=2))
