"""Train a paired-pad imitation policy and evaluate held-out perturbations.

No MuJoCo or Torch. Training consumes only pre-decision pad wrenches and
teacher labels. Evaluation uses object truth for scoring, never for control.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from embuddies.contact import ContactWorld, TactilePolicy
from embuddies.cuda_contact_audit import fixture
from grip_disturbance import PADS, tactile_trigger

TRAIN = [(.6,500),(.8,500),(1.,500)]
TEST = [(.7,450),(.9,550)]
TRAIN_FORCES = list(range(-32,33,2))
TEST_FORCES = sorted([0]+list(range(-31,32,2)))
HORIZON = 70
STEPS = 5
SEED = 4511


def setup(mu,density,forces,cuda):
    scene = fixture(mu)
    body = next(b for b in scene["bodies"] if b["id"]=="payload")
    body["parts"][0]["density"] = density
    n = len(forces)
    w = ContactWorld(scene,n,workers=min(n,4),cuda=cuda)
    for i in range(51):
        w.step([[.002*i,.019,.019]]*n,10 if i else 200,observe=False)
    return w, [{"payload":[0,f,0,0,0,0]} for f in forces]


def demonstrate():
    samples,labels = [],[]
    for mu,density in TRAIN:
        w,loads = setup(mu,density,TRAIN_FORCES,False)
        switched = np.zeros(len(loads),dtype=bool)
        for k in range(12):
            readings = w.sense(PADS)
            trigger = tactile_trigger(readings)
            for i in np.flatnonzero(~switched):
                samples.append(readings[i])
                labels.append(bool(trigger[i]))
            switched |= trigger
            actions = [[.1,c,c] for c in np.where(switched,.025,.019)]
            w.step(actions,STEPS,wrenches=loads if k<10 else None,observe=False)
    return samples,labels


def augment(samples,labels):
    """Vary contact scale and tangential direction, preserving expert labels."""
    rng = np.random.default_rng(SEED)
    raw = np.array(samples)
    groups = [raw]
    for _ in range(16):
        scale = rng.uniform(.35,2.,size=raw.shape[:2])
        angle = rng.uniform(-np.pi,np.pi,size=raw.shape[:2])
        c,s = np.cos(angle),np.sin(angle)
        row = raw.copy()
        for j in (1,4):
            row[:,:,j] = raw[:,:,j]*c - raw[:,:,j+1]*s
            row[:,:,j+1] = raw[:,:,j]*s + raw[:,:,j+1]*c
        row *= scale[:,:,None]
        # Keep only transformations that preserve bilateral contact status.
        usable = np.all((raw[:,:,0]>=.1)==(row[:,:,0]>=.1),axis=1)
        row[~usable] = raw[~usable]
        np.testing.assert_array_equal(tactile_trigger(row),labels)
        groups.append(row)
    return np.concatenate(groups).tolist(),labels*len(groups)


def evaluate(mu,density,policy,cuda,forces,vertical):
    w,loads = setup(mu,density,forces,cuda)
    for load in loads:
        load["payload"][2] = vertical*load["payload"][1]
    initial = w.snapshot()
    base = [[.1,.019,.019]]*len(loads)
    high = [[.1,.025,.025]]*len(loads)
    rows = []
    for method in ("fixed","strong","teacher","learned"):
        w.restore(initial)
        triggers = np.full(len(loads),-1)
        if method in ("teacher","learned"):
            result = w.tactile_reflex(PADS,base,high,HORIZON,STEPS,
                policy=policy if method=="learned" else None,wrenches=loads,window=(0,10))
            triggers[:] = result["trigger_indices"]
            final = w.observe()
        elif method=="strong":
            triggers[:] = 0
        # Score a full replay. Verify each latch from sensor readings alone,
        # then compare the complete final state to the resident run.
        first = w.restore(initial)
        def positions(obs):
            return np.array([r["bodies"]["payload"]["pos"] for r in obs])
        path = [positions(first)]
        pads = []
        replay = np.full(len(loads),-1)
        for k in range(HORIZON):
            if method in ("teacher","learned"):
                sample = w.sense(PADS)
                yes = tactile_trigger(sample) if method=="teacher" else np.array(policy.logits(sample))>=0
                replay[(replay<0)&yes] = k
            active = (triggers>=0)&(triggers<=k)
            actions = [high[i] if on else base[i] for i,on in enumerate(active)]
            obs = w.step(actions,STEPS,wrenches=loads if k<10 else None)
            path.append(positions(obs))
            pads.append(np.asarray(w.sense(PADS))[:,:,0])
        if method in ("teacher","learned"):
            np.testing.assert_array_equal(triggers,replay)
            assert obs==final
        xyz = np.stack(path)
        normal = np.stack(pads)
        for i,f in enumerate(forces):
            slip = float(abs(xyz[:,i,1]-xyz[0,i,1]).max())
            held = bool(np.all(xyz[:,i,2]>.21))
            bilateral = bool(np.all(normal[-10:,i,:]>.01))
            rows.append(dict(method=method,mu=mu,density=density,force_N=f,
                trigger=int(triggers[i]),peak_slip_mm=1000*slip,held=held,bilateral=bilateral,
                stable=held and bilateral and slip<=.01,
                mean_pad_N=float(normal[:,i,:].mean()),final_xyz=xyz[-1,i].tolist()))
    return rows


def summarize(rows):
    result = {}
    for name in ("fixed","strong","teacher","learned"):
        subset = [r for r in rows if r["method"]==name]
        result[name] = dict(total=len(subset),stable=sum(r["stable"] for r in subset),
            held=sum(r["held"] for r in subset),mean_pad_N=float(np.mean([r["mean_pad_N"] for r in subset])))
    t,l = [[r for r in rows if r["method"]==m] for m in ("teacher","learned")]
    result["same_trigger"] = sum(a["trigger"]==b["trigger"] for a,b in zip(t,l))
    result["same_outcome"] = sum(a["stable"]==b["stable"] for a,b in zip(t,l))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--cuda",action="store_true")
    parser.add_argument("--augment",action="store_true")
    parser.add_argument("--challenge",action="store_true")
    parser.add_argument("--checkpoint",type=Path,help="load frozen policy without training")
    args = parser.parse_args()
    test = [(.65,425),(.95,575)] if args.challenge else TEST
    forces = [float(i)+.25 for i in range(-32,33,2)] if args.challenge else TEST_FORCES
    vertical = .15 if args.challenge else 0.
    args.out.mkdir(exist_ok=True,parents=True)
    assert set(TRAIN_FORCES)&set(TEST_FORCES)=={0}
    if args.checkpoint:
        if args.augment:
            parser.error("choose training or checkpoint evaluation")
        raw = args.checkpoint.read_bytes()
        x,y = [],[]
    else:
        x,y = demonstrate()
        if args.augment:
            x,y = augment(x,y)
        trained = TactilePolicy.fit(x,y,seed=SEED,epochs=300)
        raw = json.dumps(trained.to_dict(),allow_nan=False).encode()
    checkpoint = args.out/"tactile-policy.json"
    if checkpoint.exists() and checkpoint.read_bytes()!=raw:
        raise FileExistsError("use a fresh output directory for a different model")
    if not checkpoint.exists():
        checkpoint.write_bytes(raw)
    policy = TactilePolicy.from_dict(json.loads(checkpoint.read_bytes()))
    if not args.checkpoint:
        assert policy.logits(x)==trained.logits(x)
    report = dict(seed=SEED,epochs=300,train=TRAIN,test=test,augmented=args.augment,vertical_ratio=vertical,train_forces=TRAIN_FORCES,
        test_forces=forces,samples=len(y),positives=sum(y),
        sha256=hashlib.sha256(raw).hexdigest(),runs={})
    if args.checkpoint:
        for key in ("seed","epochs","train","augmented","train_forces"):
            del report[key]
        report["frozen_input"]=True
    print("frozen",report["sha256"],len(y),sum(y),flush=True)
    for backend in (["cpu","cuda"] if args.cuda else ["cpu"]):
        rows = [r for mu,density in test for r in evaluate(mu,density,policy,backend=="cuda",forces,vertical)]
        stats = summarize(rows)
        print(backend,stats,flush=True)
        report["runs"][backend]=dict(summary=stats,rows=rows)
        if backend=="cuda":
            for a,b in zip(report["runs"]["cpu"]["rows"],rows,strict=True):
                assert (a["trigger"],a["stable"])==(b["trigger"],b["stable"])
                np.testing.assert_allclose(a["final_xyz"],b["final_xyz"],atol=1e-7,rtol=1e-7)
    (args.out/"imitation.json").write_text(json.dumps(report,allow_nan=False,indent=2))
