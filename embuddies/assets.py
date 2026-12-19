"""Content-addressed, versioned, standalone mesh registry."""

from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlsplit
import json, hashlib, tempfile, shutil, re
from ._native import install_asset


def fetch(url, dest, limit):
    if urlsplit(url).scheme != "https":
        raise ValueError("HTTPS required")
    with urlopen(url, timeout=20) as response:
        if urlsplit(response.url).scheme != "https":
            raise ValueError("insecure redirect")
        with dest.open("wb") as f:
            while data := response.read(65536):
                limit -= len(data)
                if limit < 0:
                    raise ValueError("size limit")
                f.write(data)


class Catalog:
    def __init__(self, root, manifest):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = {}
        for row in manifest["assets"]:
            key = (row["id"], row["version"])
            if (
                key in self.index
                or not row["license"]
                or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
                or row["format"] not in ("stl", "glb", "ply", "obj")
            ):
                raise ValueError("invalid metadata")
            self.index[key] = dict(row)

    @classmethod
    def remote(cls, root, url, digest):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "catalog"
            fetch(url, p, 2**20)
            if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                raise ValueError("index digest")
            return cls(root, json.loads(p.read_bytes()))

    def search(self, *tags):
        return [
            key
            for key, row in self.index.items()
            if set(tags) <= set(row.get("tags", []))
        ]

    def part(self, key, name, offline=False):
        r = self.index[key]
        h = r["sha256"]
        dst = self.root / (h + "." + r["format"])
        if not dst.is_file() or hashlib.sha256(dst.read_bytes()).hexdigest() != h:
            blob = self.root / h
            if not blob.is_file() or hashlib.sha256(blob.read_bytes()).hexdigest() != h:
                if offline:
                    raise FileNotFoundError(h)
                with tempfile.TemporaryDirectory(dir=self.root) as d:
                    source = Path(d) / "download"
                    fetch(r["url"], source, 256 * 1024 * 1024)
                    install_asset(str(source), str(self.root), h)
            with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as f:
                with blob.open("rb") as src:
                    shutil.copyfileobj(src, f)
            Path(f.name).replace(dst)
        return dict(
            id=name,
            kind="file",
            file=dst.name,
            scale=r.get("meters_per_unit", 1.0),
            asset=dict(id=key[0], version=key[1], sha256=h, license=r["license"]),
        )
