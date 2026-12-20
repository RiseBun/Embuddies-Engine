"""Check the packaged Core 2 Studio page, strict reader and independent runs."""
import sys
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
