"""Check the packaged Core 2 Studio page, strict reader and independent runs."""
import sys
import json
from audit_studio_cli import EX, run, call, client

with run(sys.argv[1], EX / "linear.json") as url:
    def get(path):
        with client.open(url + path, timeout=5) as r:
            return r.read().decode("utf8")

    assert '/core2' in get("")
    assert '/core2.js' in get("core2")
    assert 'fetch(' in get("core2.js") and "canvas" in get("core2.css")
    xml = get("core2.xml")
    args = dict(xml=xml, control=[.4, .02], steps=500)
    out = call(url, "core2", **args)
    assert len(out["states"]) == len(out["sensors"]) == 500
    assert out["sensors"][0] == [0, [0, 0]]
    assert abs(out["states"][-1][0]-1) < 1e-12
    for change in [dict(control=[]), dict(steps=2049),
                   dict(xml=xml.replace("<worldbody>", "<worldbody><geom/>")),
                   dict(xml='<mujoco><include file="missing.xml"/></mujoco>')]:
        call(url, "core2", bad=True, **{**args, **change})
    assert call(url, "core2", **args) == out
    print("Core 2 Studio, XML, controls, sensor timestamps, rejection, reset OK")

# A dedicated session has no legacy world, renderer or contact context.
with run(sys.argv[1], "--core2") as url:
    assert 'id="scene"' in get("")
    assert 'webgl2' in get("core2-view.js")
    assert not json.loads(get("core2/config"))["legacy"]
    args = dict(xml=get("core2.xml"), control=[.15, -.04], steps=72,
                worlds=33, lane=4, spread=.5, backend="cpu")
    base = call(url, "core2", **args)
    assert base["engine"] == "core2" and base["backend"] == "cpu"
    assert len(base["poses"]) == 72 and len(base["poses"][0]) == 3
    assert base["poses"][0] != base["poses"][-1] and len(base["visuals"]) >= 3
    assert len(base["final_states"]) == 33
    assert base["final_states"][4] == sum(base["states"][-1][1:], [])
    assert base["final_states"][0] != base["final_states"][-1]
    for bad in [dict(worlds=0), dict(lane=33), dict(backend="unknown")]:
        call(url, "core2", bad=True, **{**args, **bad})
    if "--cuda" in sys.argv:
        import math
        gpu = call(url, "core2", **{**args, "backend": "cuda"})
        assert gpu["backend"] == "cuda" and gpu["device"] != "CPU"
        for a, b in zip(base["final_states"], gpu["final_states"]):
            assert all(math.isclose(x, y, abs_tol=1e-10) for x, y in zip(a, b))
        print("Studio Core 2 CUDA", gpu["device"], "33 independent final states OK")
    print("Standalone Core 2 scene, poses and lane selection OK")
