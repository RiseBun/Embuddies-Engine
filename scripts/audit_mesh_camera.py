"""Check derived MJCF camera surfaces, label maps and Studio picking."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from audit_studio_cli import EX, call, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    xml = EX/"channel.xml"
    camera = dict(cam=[68, -18, .72, 1.55], focus=[.13, 0, .555], rev=0)
    with run(args.binary, xml) as url:
        view = call(url, "frame", True, **camera)
        assert view != call(url, "frame", True, collision=True, **camera)
        hit = call(url, "pick", uv=[.4, .55], **camera)
        assert hit["part"] == "fork" and not hit["visual"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root/"actions.json"
        path.write_text("[[0,0],[1,1]]")
        for device in (["cpu", "cuda"] if args.cuda else ["cpu"]):
            out = root/device
            opts = ["--cuda", "0"] if device == "cuda" else []
            subprocess.check_call([args.binary, "simulate", xml, path, "--frames", out,
                                   "--visual", *opts], stdout=subprocess.DEVNULL)
            meta = json.loads((out/"camera.json").read_text())
            assert meta["frames"] == 3
            labels = meta["camera_labels"]
            hidden = labels.index(["rotor", "fork"])+1
            visible = labels.index(["rotor", "fork@surface"])+1
            ids = np.fromfile(out/"part.u16", dtype="<u2").reshape(3, -1)
            assert not (ids == hidden).any()
            assert (ids == visible).any(axis=1).all()
            print(device, "visible mesh pixels", (ids == visible).sum(axis=1))


if __name__ == "__main__":
    main()
