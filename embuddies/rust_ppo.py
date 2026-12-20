"""Engine JSON training bridge. Policy, rollout memory and optimizer live in Rust."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ._native import ReachCurriculum, RustPolicy, RustPpo, CudaPpo, tracking_rollout, actor_rollout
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
    gpu_actor=device=="cuda"
    if mode!="rust_ppo" or warp_worlds or device not in ("auto","cpu","cuda"):
        raise ValueError("invalid Rust PPO backend")
    if gpu_actor and (not cuda_physics or host_exchange):
        raise ValueError("CUDA policy needs --cuda-physics without --host-exchange")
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
        if gpu_actor:
            trainer=CudaPpo(env.batch._batch if contacts else env.batch,horizon,seed)
        else:
            trainer=RustPpo(d,n,horizon,seed)
        course=ReachCurriculum(n,d,len(paths),seed) if curriculum else None
        rng=np.random.default_rng(seed)
        targets=np.random.default_rng(seed+10000).uniform(-.7,.7,(n,d))
        history=[]
        transfer={}
        def collect(sim,controller,goals,drive,std=0.,rate=None):
            if drive is not None:
                drive=tuple(np.asarray(x).ravel().tolist() for x in drive)
            if gpu_actor and controller is trainer:
                targets=np.asarray(goals,dtype="f")
                if targets.shape!=(n,d):
                    raise ValueError("targets")
                reward,tail,_,loss,upload,download=trainer.train(
                    sim.center.tolist(),sim.scale.tolist(),targets.ravel().tolist(),
                    sim.decimation,std,rate,drive,isolated=True)
                transfer.update(mode="cuda_resident_ppo",upload_bytes=upload,
                                download_bytes=download,control_step_transfers=0,
                                trajectory_bytes=0,optimizer_bytes=0,frame_bytes=0,horizon=horizon)
                return reward,tail,loss
            sim.reset(goals)
            batch=sim.batch._batch if contacts else sim.batch
            args=(batch,controller,sim.center.tolist(),sim.scale.tolist(),
                  sim.goal.ravel().tolist(),sim.decimation,horizon,std,drive)
            if gpu_actor:
                return actor_rollout(*args)[:3]
            reward,tail,pos=tracking_rollout(*args,not host_exchange)
            return reward,tail,trainer.update(rate) if controller is trainer else pos

        def evaluate(policy,drive=None):
            _,tail,positions=collect(test,policy,targets,drive)
            held=np.frombuffer(bytes(tail),dtype="u1").reshape(5,n).all(axis=0)
            final=np.asarray(positions).reshape(n,d)
            return dict(held5=int(held.sum()),mae=float(abs(final-targets).mean()))
        init=RustPolicy(trainer.checkpoint())
        before=evaluate(init)
        if course:
            _,gain,bias=course.stress()
            stress=gain,bias
            stress_before=evaluate(init,stress)
        if gpu_actor:
            # Before-evaluation may have used the very same batch.
            env.reset(targets)
        for k in range(updates):
            drive=None
            if course:
                levels=course.levels
                goals,gain,bias=course.begin()
                drive=gain,bias
            else:
                goals=rng.uniform(-.7,.7,(n,d))
            reward,tail,loss=collect(env,trainer,goals,drive,.32*(1-.85*k/updates),
                                     .003*(1-.9*k/updates))
            if course:
                wins=course.finish(bytes(tail))
                history.append(dict(round=k+1,levels=levels,held5=wins,timeouts=n-sum(wins),next_levels=course.levels))
            stats=dict(zip(("policy_loss","value_loss","approx_kl","clip_fraction"),
                           loss))
            write(out/"progress.json",dict(done=k+1,total=updates,reward=reward,**stats))
        raw=trainer.checkpoint()
        write(out/"policy.emb",raw)
        saved=RustPolicy((out/"policy.emb").read_bytes())
        result=dict(algorithm=mode,optimizer="rust-adam",rollout="rust",seed=seed,device="cuda" if gpu_actor else "cpu",worlds=n,
                    dof=d,updates=updates,steps=n*horizon*updates,eval_worlds=n,
                    before=before,after=evaluate(saved),loss=stats,contacts=contacts,
                    eval_sha256=inputs[evaluation],policy_sha256=sha256(raw).hexdigest(),
                    train_sha256=[inputs[p] for p in paths],physics="emb-cuda" if cuda_physics else "emb-dynamics",
                    physics_device=getattr(env,"physics_device","cpu"),exchange="host" if cuda_physics else None,
                    contact_response=getattr(env,"contact_response",None),
                    collision_proxies=getattr(env,"collision_proxies",{}))
        result.update(policy_device="cuda" if gpu_actor else "cpu",optimizer_device="cuda" if gpu_actor else "cpu")
        if gpu_actor:
            result.update(rollout="rust-cuda",exchange="horizon",tracking_transfer=transfer)
        elif contacts and cuda_physics:
            read,frame=env.batch._batch.tracking_bytes
            result["tracking_transfer"]=dict(mode="full" if host_exchange else "joints_then_full",
                device_to_host_bytes_per_rollout=read,full_bytes_per_rollout=horizon*frame,
                extra_device_bytes=0 if host_exchange else frame)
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
