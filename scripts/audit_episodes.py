"""Run an interrupted collection on a fresh directory, then verify all artifacts."""
from pathlib import Path
import argparse
import json
import os
import subprocess as sp
import time
import h5py
import numpy as np
from audit_family import audit
from embuddies.episodes import pack

EX = Path(__file__).resolve().parents[1]/"examples"


def run(binary, root):
    root.mkdir()
    # The executable never dispatches to Python. Only this audit and packing use it.
    env = dict(os.environ,EMB_PYTHON=str(root/"absent"))
    def cli(*args):
        return json.loads(sp.check_output([binary,*args],cwd=root,env=env))
    source = json.loads((EX/"transfer.json").read_text())
    source["variations"] = [
        dict(body="payload",part="payload_shape",field="density",min=300,max=2400),
        dict(body="payload",part="payload_shape",field="friction",min=.015,max=1.),
        dict(body="payload",visual="housing",field="rgba",
             min=[.15,.12,.08,1],max=[.95,.82,.94,1])]
    (root/"family.json").write_text(json.dumps(source,indent=2))
    controls = ["--actions",EX/"transfer-actions.json","--stride","20","--episodes","8",
                "--frames","--visual","--studio","--seed","73"]
    target=root/"mixed"
    proc=sp.Popen([binary,"episodes","family.json",target,*controls,"--workers","1"],
                  env=env,cwd=root)
    try:
        deadline=time.monotonic()+120
        while not (target/"episode-000000").exists():
            if proc.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError("no progress before interruption test")
            time.sleep(.005)
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
    assert proc.returncode!=0 and not (target/"complete.json").exists()
    done = {p:p.stat().st_mtime_ns for p in target.glob("episode-*/states.jsonl")}
    assert 0<len(done)<8
    start=time.perf_counter()
    resumed=cli("episodes","family.json",target,*controls,"--workers","4","--resume")
    elapsed=time.perf_counter()-start
    assert resumed["reused"]==len(done) and resumed["written"]==8-len(done)
    assert all(p.stat().st_mtime_ns==mtime for p,mtime in done.items())
    print("RESUMED",resumed,flush=True)
    pack(target,root/"mixed.h5")
    mixed=audit(root/"mixed.h5")
    assert mixed["frames"]==488 and mixed["samples"]==480 and mixed["successes"] is None
    summary=[]
    with h5py.File(root/"mixed.h5") as f:
        for i,d in enumerate(f["data"].values()):
            doc=json.loads(d["scene.json"][()])
            payload=next(b for b in doc["bodies"] if b["id"]=="payload")
            part=payload["parts"][0]
            surface=next(p for p in payload["visuals"] if p["id"]=="housing")
            obs=d["observations"]
            z=obs["qpos"][:,5]
            summary.append(dict(index=i,density=part["density"],friction=part["friction"],
                                color=surface["rgba"],height_mm=((z-z[0])*1000).tolist(),
                                hold_mm=float((z[40]-z[0])*1000)))
            assert doc["sample"]["index"]==i
    assert len({tuple(r["color"]) for r in summary})==8
    assert len({r["density"] for r in summary})==8
    print("MIXED",mixed,flush=True)
    shooting=["--episodes","8","--seed","73","--shooting","--frames"]
    for name,n in [("one","1"),("four","4")]:
        cli("episodes",EX/"linear.json",name,*shooting,"--workers",n)
    assert (root/"one/complete.json").read_bytes()==(root/"four/complete.json").read_bytes()
    pack(root/"four",root/"shooting.h5")
    scores=audit(root/"shooting.h5")
    assert scores["episodes"]==8
    print("SHOOTING",scores,flush=True)
    # Corrupt only the throwaway serial comparison directory.
    with (root/"one/episode-000003/rgb.u8").open("ab") as f:
        f.write(b"bad")
    try:
        pack(root/"one",root/"bad.h5")
    except ValueError as error:
        assert "corrupted episode file" in str(error)
    else:
        raise AssertionError("damaged data accepted")
    assert not (root/"bad.h5").exists()
    result=sp.run([binary,"episodes",EX/"linear.json","one",*shooting,"--resume"],
                  cwd=root,env=env,capture_output=True)
    assert result.returncode and b"published episode mismatch" in result.stderr
    cli("ppo",EX/"linear.json",EX/"linear.json","training","--updates","8",
        "--worlds","8","--workers","2","--seed","7")
    cli("episodes",EX/"linear.json","policy","--episodes","3","--policy","training")
    pack(root/"policy",root/"policy.h5")
    policy=audit(root/"policy.h5")
    with h5py.File(root/"policy.h5") as f:
        for i in range(3):
            demo=f["data"][f"demo_{i}"]
            path=root/"policy"/f"episode-{i:06}"/"scene.json"
            actions=root/f"rollout-{i}.json"
            cli("rollout",path,"training",actions,"--steps",str(len(demo["actions"])))
            np.testing.assert_allclose(demo["actions"][:],json.loads(actions.read_text()),atol=1e-12,rtol=0)
    report=dict(mixed=mixed,draws=summary,shooting=scores,policy=policy,resumed=resumed,
                resume_seconds=elapsed,serial_equal=True,corruption_rejected=True)
    (root/"audit.json").write_text(json.dumps(report,indent=2))
    print("POLICY",policy,"EPISODES_OK")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("binary",type=Path)
    parser.add_argument("out",type=Path)
    opts=parser.parse_args()
    run(opts.binary.resolve(),opts.out.resolve())
