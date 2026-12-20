"""Compare native Studio and offline RGB-D without Python bindings or a GPU SDK."""
import argparse
import json
from pathlib import Path
from statistics import median
import struct
import subprocess as sp
import tempfile
import time

import numpy as np

from audit_studio_cli import call, run, EX


def compare(a, b):
    assert len(a)==len(b) and a
    diff=np.abs(np.frombuffer(a,np.uint8).astype(np.int16)-np.frombuffer(b,np.uint8))
    peak=int(diff.max())
    assert peak<=1, (peak,int((diff>1).sum()))
    return peak


def studio(binary, ordinal, repeat):
    cam=[63,-22,.88,1.55]
    result={}
    with run(binary,EX/"transfer.json","--actions",EX/"transfer-actions.json","--stride","20",
             "--cuda",str(ordinal)) as url:
        def capture(gpu,rev,**opts):
            data=call(url,"frame",True,cam=cam,gpu=gpu,rev=rev,**opts)
            w,h=struct.unpack("<II",data[:8])
            assert len(data)==8+3*w*h
            return data[8:]
        info=call(url,"state")["cuda"]
        assert info["uploads"]==0
        initial=capture(True,0)
        assert call(url,"state")["cuda"]["uploads"]==1
        assert call(url,"seek",rev=0,to=35)["at"]==35
        for name,opts in [("draft",dict(draft=True)),("material",{}),("collision",dict(collision=True)),
                          ("sensor",dict(flat=True)),("quality",dict(quality=True))]:
            times={True:[],False:[]}
            peak=0
            for i in range(repeat):
                images={}
                for gpu in ((True,False) if i%2==0 else (False,True)):
                    start=time.perf_counter()
                    images[gpu]=capture(gpu,1,**opts)
                    times[gpu].append(1000*(time.perf_counter()-start))
                peak=max(peak,compare(images[True],images[False]))
            result[name]=dict(cpu_ms=median(times[False]),cuda_ms=median(times[True]),max_rgb=peak)
            print(name,result[name],flush=True)
        assert call(url,"state")["cuda"]["uploads"]==1
        op=dict(op="visual",body="payload",part="housing",value=dict(rgba=[.01,.8,.1,1.]))
        call(url,"edit",rev=1,ops=[op])
        update=capture(True,2)
        assert update!=initial
        compare(update,capture(False,2))
        assert call(url,"state")["cuda"]["uploads"]==2
        call(url,"undo",rev=2)
        assert initial==capture(True,3)
        assert call(url,"state")["cuda"]["uploads"]==3
        result["device"]=call(url,"state")["cuda"]
    return result


def offline(binary, ordinal, root):
    scene=EX/"transfer.json"
    actions=EX/"transfer-actions.json"
    family=json.loads(scene.read_bytes())
    family["variations"]=[
        dict(body="payload",part="payload_shape",field="density",min=300,max=2400),
        dict(body="payload",visual="housing",field="rgba",
             min=[.15,.12,.08,1],max=[.95,.82,.94,1])]
    (root/"family.json").write_text(json.dumps(family))
    def cli(*args):
        return sp.run([binary,*args],cwd=root,capture_output=True,check=True).stdout
    commands=["--episodes","4","--actions",actions,"--stride","20","--frames","--visual","--studio"]
    trajectories=[]
    for name,flags in (("cpu",[]),("gpu",["--cuda",str(ordinal)])):
        trajectories.append(cli("simulate",scene,actions,"--stride","20","--frames",name,
                                "--visual","--studio",*flags))
        cli("episodes","family.json",name+"-batch",*commands,"--workers","4",*flags)
    assert trajectories[0]==trajectories[1]
    resumed=cli("episodes","family.json","gpu-batch",*commands,"--workers","1","--cuda",str(ordinal),"--resume")
    assert json.loads(resumed)["reused"]==4
    assert sp.run([binary,"episodes","family.json","gpu-batch",*commands,"--resume"],
                  cwd=root,capture_output=True).returncode!=0
    peak=frames=0
    for suffix in [""]+[f"-batch/episode-{i:06}" for i in range(4)]:
        cpu=root/("cpu"+suffix)
        gpu=root/("gpu"+suffix)
        c=json.loads((cpu/"camera.json").read_bytes())
        g=json.loads((gpu/"camera.json").read_bytes())
        assert g.pop("camera_batches")==4
        assert g.pop("camera_device") and c==g
        frames+=c["frames"]
        for name in ("states.jsonl","part.u16","depth.f32","normal.f32"):
            assert (cpu/name).read_bytes()==(gpu/name).read_bytes(),(suffix,name)
        peak=max(peak,compare((cpu/"rgb.u8").read_bytes(),(gpu/"rgb.u8").read_bytes()))
    return dict(frames=frames,max_rgb=peak,identical_depth_normal_id=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("binary",type=Path)
    parser.add_argument("--device",type=int,default=0)
    parser.add_argument("--repeat",type=int,default=5)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    binary=args.binary.resolve()
    data=studio(binary,args.device,args.repeat)
    with tempfile.TemporaryDirectory() as directory:
        data["offline"]=offline(binary,args.device,Path(directory))
    print(data["offline"])
    if args.out:
        with args.out.open("x") as f:
            json.dump(data,f,indent=2)
