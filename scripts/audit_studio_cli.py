"""Black-box verification of emb studio. No Python binding or simulator required."""
import argparse
import tempfile
from pathlib import Path
import subprocess as sp,json,urllib.request as ur,urllib.error as ue,struct
from contextlib import contextmanager
@contextmanager
def run(binary,*args):
    p=sp.Popen([binary,"studio",*args,"--port","0"],stdout=sp.PIPE,text=True)
    try:
        url=p.stdout.readline().strip()
        assert url.startswith("http://127.0.0.1:"),url
        yield url
    finally:
        if p.poll() is None:p.terminate()
        p.wait(timeout=8)
client=ur.build_opener(ur.ProxyHandler({}))
def call(url,op,raw=False,bad=False,origin=None,**kw):
    headers={"X-Emb-Studio":"1"}
    if origin:headers["Origin"]=origin
    try:
        with client.open(ur.Request(url+op,json.dumps(kw).encode(),headers),timeout=20) as resp:
            body=resp.read()
    except ue.HTTPError as e:
        if bad and e.code==400:return e.read().decode()
        raise AssertionError(e.read()) from e
    assert not bad
    return body if raw else json.loads(body)

EX=Path(__file__).resolve().parents[1]/"examples"


def verify(binary):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        def cli(*args):
            sp.run([binary,*args],cwd=root,check=True,stdout=sp.DEVNULL)
        scene=EX/"transfer.json"
        cli("episodes",scene,"demos","--episodes","3","--actions",EX/"transfer-actions.json",
            "--stride","20","--servo",EX/"transfer-servo.json")
        cli("imitate","demos","policy","--sensor","left","left_shape","--sensor","right","right_shape")
        cli("episodes",scene,"batch","--episodes","1","--imitation","policy")
        rows=[json.loads(x) for x in (root/"batch/episode-000000/states.jsonl").read_bytes().splitlines()]
        assert len(rows)==61
        with run(binary,scene,"--imitation",root/"policy") as url:
            s=call(url,"state")
            assert s["driver"]=="imitation" and s["length"]==60
            assert "origin rejected" in call(url,"state",bad=True,origin="https://example.invalid")
            cam=[63,-22,.88,1.55]
            raw=call(url,"frame",True,rev=0,cam=cam,draft=True)
            w,h=struct.unpack("<II",raw[:8])
            assert len(raw)==8+w*h*3 and len(set(raw[8:]))>50
            assert raw!=call(url,"frame",True,rev=0,cam=cam,draft=True,collision=True)
            pick=call(url,"pick",rev=0,cam=cam,uv=[.5,.5],end=[.52,.52],axis="xy")
            assert pick["hit"] and pick["delta"][2]==0 and any(pick["delta"])
            for k in [*range(1,61),20,39,1,60]:
                s=call(url,"seek",rev=s["rev"],to=k)
                for key in ("tick","qpos","qvel","action","ncon","part_impulse"):
                    assert s["row"][key]==rows[k][key],(k,key)
            assert call(url,"seek",bad=True,rev=0,to=1)
            assert call(url,"seek",bad=True,rev=s["rev"],to=61)
            assert call(url,"state")["row"]==s["row"]
            print("Native Studio: 60 matching control steps, 4 seeks, camera and pick verified")
    with run(binary,EX/"linear.json") as url:
        s=call(url,"state")
        assert s["driver"]=="manual"
        call(url,"seek",rev=0,to=1,action=[.2])
        assert call(url,"seek",bad=True,rev=1,to=2,action=[5])
        assert call(url,"state")["rev"]==1
        assert call(url,"edit",bad=True,rev=1,ops=[dict(op="body",body="absent",value=dict(pos=[0,0,0]))])
        op=dict(op="part",body="payload",part="disc",value=dict(finish="coat"))
        change=call(url,"edit",rev=1,ops=[op])
        assert change["at"]==0 and change["scene"]!=s["scene"]
        assert call(url,"undo",rev=2)["scene"]==s["scene"]
        assert call(url,"redo",rev=3)["scene"]==change["scene"]
        print("Native Studio: valid edits, actuator limits and rollback verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("binary",type=Path)
    verify(parser.parse_args().binary.resolve())
