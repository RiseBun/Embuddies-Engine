"""Compare MJCF exclusion masks, frictionless contact and option flags."""
import argparse
from pathlib import Path
import tempfile
import json
import numpy as np
from compare_mjcf import check
from compare_elliptic import fixture


def models():
    text = fixture("sphere", 1, 2, .5, 1, .07)
    for name, a, b in [
        ("oneway", 'contype="2" conaffinity="0"', 'contype="0" conaffinity="2"'),
        ("mismatch", 'contype="2" conaffinity="0"', 'contype="0" conaffinity="4"'),
        ("visual", "", 'contype="0" conaffinity="0"'),
        ("frictionless", 'condim="1"', 'condim="1"'),
        ("max_dimension", 'condim="1"', 'condim="3"'),
    ]:
        model = text.replace('name="floor"', f'name="floor" {a}').replace(
            'name="contact"', f'name="contact" {b}')
        yield name, model
        if name == "frictionless":
            yield "normal_pyramid", model.replace("elliptic", "pyramidal")
    for flag in ["gravity", "contact"]:
        yield flag, text.replace("</mujoco>", f'<option><flag {flag}="disable"/></option></mujoco>')
    yield "exclude", text.replace("</mujoco>",
        '<contact><exclude body1="load" body2="world"/></contact></mujoco>')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        for key, text in models():
            scene = Path(tmp)/(key+".xml")
            scene.write_text(text)
            report[key] = check(args.binary, Path(tmp), scene, np.empty((160,0)), args.cuda)
            print(key, report[key], flush=True)
    args.output.write_text(json.dumps(report, indent=2))
