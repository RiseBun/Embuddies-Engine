"""Offline MuJoCo 3.3.1 comparison of compliant articulated and rigid equalities."""
from pathlib import Path
import argparse
import json
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
from compare_equalities import compare, corpus, text, body


def cases():
    profiles = [
        ("standard", [.02, 1.], [.9, .95, .001, .5, 2.], 1.),
        ("direct", [-1700., -80.], [.8, .92, .008, .4, 2.5], .65),
        ("flat", [.035, .8], [.88, .88, 0., .5, 1.], 1.4),
    ]
    for label, ref, imp, scale in profiles:
        for name, scene, xml, eq, n, steps in corpus():
            if "equalities" not in scene:
                continue
            scene["rotation_integrator"] = "euler"
            root = ET.fromstring(eq)
            for e, node in zip(scene["equalities"], root, strict=True):
                e.update(solref=ref, solimp=imp)
                if label != "standard":
                    node.set("solref", text(ref))
                    node.set("solimp", text(imp))
                if e["type"] == "weld":
                    e["torquescale"] = scale
                    node.set("torquescale", str(scale))
            yield name+"_"+label, scene, xml, ET.tostring(root, encoding="unicode"), n, steps
        obj = body("pendulum", [0, 0, 1], dict(type="free"))
        anchor = [.1, 0., .05]
        scene = dict(rotation_integrator="euler", bodies=[obj], equalities=[
            dict(type="connect", a="pendulum", local_a=anchor, local_b=[.1, 0., 1.05],
                 solref=ref, solimp=imp)])
        xml = '<body name="pendulum" pos="0 0 1"><freejoint/><geom type="box" size=".03 .04 .05"/></body>'
        eq = f'<equality><connect body1="pendulum" anchor="{text(anchor)}" solref="{text(ref)}" solimp="{text(imp)}"/></equality>'
        yield "connect_"+label, scene, xml, eq, 0, 1000


    # The same two materials and shapes used in the ordinary load sweep.
    for name, scene, xml, _, n, steps in corpus():
        if not name.startswith("load") or not name.endswith("0.05"):
            continue
        scene.update(rotation_integrator="euler", equalities=[
            dict(type="connect", a="load", local_b=[0., 0., .05], solref=[.02, 1.])])
        xml = xml.replace("<body pos", '<body name="load" pos')
        eq = '<equality><connect body1="load" anchor="0 0 0" solref=".02 1"/></equality>'
        yield name, scene, xml, eq, n, steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    assert mj.__version__ == "3.3.1"
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        for name, *case in cases():
            r = compare(args.binary.resolve(), Path(folder), name, *case, args.cuda)
            print(name, r, flush=True)
            results[name] = r
            args.output.write_text(json.dumps(results, indent=2, allow_nan=False))
    for name, r in results.items():
        if name.startswith("load"):
            assert r["peak_coordinate"] < 1e-8, name
            assert r["peak_force_error_N"] < 1e-5, name
            assert r["steady_error_N"] < 1e-5, name
        else:
            assert r["peak_coordinate"] < 1e-7, name
        if args.cuda:
            assert r["cuda_max"] < 1e-6, name


if __name__ == "__main__":
    main()
