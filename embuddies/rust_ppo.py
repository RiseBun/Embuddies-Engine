"""Engine JSON training bridge. Policy, rollout memory and optimizer live in Rust."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ._native import ReachCurriculum, RustPolicy, RustPpo
from .contact import ContactReach
from .dynamics import IndependentReach, CudaReach
from .robot import chain


def write(path, data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes(data if isinstance(data,bytes) else json.dumps(data,allow_nan=False).encode())
    tmp.replace(path)


def run(out,dof=3,updates=240,seed=7,mode="rust_ppo",device="auto",train=None,
        test_xml=None,warp_worlds=0,worlds=None,independent=False,contacts=False,
        cuda_physics=False,host_exchange=False,curriculum=False):
    if mode!="rust_ppo" or warp_worlds or device not in ("auto","cpu"):
        raise ValueError("Rust PPO uses CPU optimization; select --cuda-physics for GPU simulation")
    if (contacts and independent) or (host_exchange and not cuda_physics):
        raise ValueError("incompatible backend flags")
    if updates<1 or bool(train)!=bool(test_xml) or seed<0:
        raise ValueError("expected positive updates, nonnegative seed and paired train/eval scenes")
    n=32 if worlds is None else worlds
    if not 1<=n<=(4096 if cuda_physics else 256):
        raise ValueError("invalid world count")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"report.json").exists() or (out/"policy.emb").exists():
        raise ValueError("choose a new training directory")
    if not train:
        train=[out/"train.json"]
        test_xml=out/"evaluation.json"
        write(train[0],chain(dof,.15))
        write(test_xml,chain(dof,.16))
    paths=list(map(Path,train))
    evaluation=Path(test_xml)
    if len(paths)>n or any(f.suffix.lower()!=".json" for f in [*paths,evaluation]):
        raise ValueError("expected Engine JSON and at least one world per scene")
    inputs={f:sha256(f.read_bytes()).hexdigest() for f in [*paths,evaluation]}
    def backend(files):
        if contacts:
            return ContactReach(files,cuda=cuda_physics)
        return (CudaReach if cuda_physics else IndependentReach)(files)
    env=backend([paths[i%len(paths)] for i in range(n)])
    test=env
    try:
        if len(paths)!=1 or inputs[paths[0]]!=inputs[evaluation]:
            test=backend([evaluation]*n)
        if env.robot.names!=test.robot.names:
            raise ValueError("joint order mismatch")
        d=len(env.q)
        horizon=32
        trainer=RustPpo(d,n,horizon,seed)
        course=ReachCurriculum(n,d,len(paths),seed) if curriculum else None
        rng=np.random.default_rng(seed)
        targets=np.random.default_rng(seed+10000).uniform(-.7,.7,(n,d))
        history=[]
        def control(values,drive):
            u=np.asarray(values).reshape(n,d)
            if drive is None:
                return u
            gain,bias=drive
            return np.clip(u*gain+bias,-1.,1.)
        def evaluate(policy,drive=None):
            x=test.reset(targets)
            held=np.ones(n,dtype=bool)
            for t in range(horizon):
                action=policy.predict(x.ravel().tolist())
                x,_,hit=test.step(control(action,drive))
                if t>=horizon-5:
                    held &= hit
            return dict(held5=int(held.sum()),mae=float(abs(x[:,:d]-targets).mean()))
        init=RustPolicy(trainer.checkpoint())
        before=evaluate(init)
        if course:
            _,gain,bias=course.stress()
            stress=gain,bias
            stress_before=evaluate(init,stress)
        for k in range(updates):
            drive=None
            if course:
                levels=course.levels
                goals,gain,bias=course.begin()
                drive=gain,bias
            else:
                goals=rng.uniform(-.7,.7,(n,d))
            x=env.reset(goals)
            tail=[]
            reward=0.
            for t in range(horizon):
                sampled=trainer.act(x.ravel().tolist(),.32*(1-.85*k/updates))
                x,r,hit=env.step(control(sampled,drive))
                trainer.reward(r.tolist())
                reward+=float(r.mean())/horizon
                if course and t>=horizon-5:
                    tail.append(hit)
            if course:
                wins=course.finish(np.stack(tail).astype("u1").tobytes())
                history.append(dict(round=k+1,levels=levels,held5=wins,timeouts=n-sum(wins),next_levels=course.levels))
            stats=dict(zip(("policy_loss","value_loss","approx_kl","clip_fraction"),
                           trainer.update(.003*(1-.9*k/updates))))
            write(out/"progress.json",dict(done=k+1,total=updates,reward=reward,**stats))
        raw=trainer.checkpoint()
        write(out/"policy.emb",raw)
        saved=RustPolicy((out/"policy.emb").read_bytes())
        result=dict(algorithm=mode,optimizer="rust-adam",seed=seed,device="cpu",worlds=n,
                    dof=d,updates=updates,steps=n*horizon*updates,eval_worlds=n,
                    before=before,after=evaluate(saved),loss=stats,contacts=contacts,
                    eval_sha256=inputs[evaluation],policy_sha256=sha256(raw).hexdigest(),
                    train_sha256=[inputs[p] for p in paths],physics="emb-cuda" if cuda_physics else "emb-dynamics",
                    physics_device=getattr(env,"physics_device","cpu"),exchange="host" if cuda_physics else None,
                    contact_response=getattr(env,"contact_response",None),
                    collision_proxies=getattr(env,"collision_proxies",{}))
        if course:
            result["curriculum"]=dict(groups=len(paths),worlds=n,horizon=horizon,levels=course.levels,
                history=history,stress_before=stress_before,stress_after=evaluate(saved,stress))
        if any(sha256(p.read_bytes()).hexdigest()!=digest for p,digest in inputs.items()):
            raise ValueError("scene changed during training")
        write(out/"report.json",result)
        print({k:v for k,v in result.items() if k!="curriculum"})
        return result
    finally:
        env.close()
        if test is not env:
            test.close()
