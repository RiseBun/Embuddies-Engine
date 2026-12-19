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

    def _resolve(self, key, offline, limit, *, materialize):
        r = self.index[key]
        h = r["sha256"]
        dst = self.root / (h + "." + r["format"])
        if not dst.is_file() or dst.stat().st_size>limit or hashlib.sha256(dst.read_bytes()).hexdigest() != h:
            blob = self.root / h
            if not blob.is_file() or blob.stat().st_size>limit or hashlib.sha256(blob.read_bytes()).hexdigest() != h:
                if offline:
                    raise FileNotFoundError(h)
                with tempfile.TemporaryDirectory(dir=self.root) as d:
                    source = Path(d) / "download"
                    fetch(r["url"], source, limit)
                    install_asset(str(source), str(self.root), h)
            if not materialize:
                return blob
            with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as f:
                with blob.open("rb") as src:
                    shutil.copyfileobj(src, f)
            Path(f.name).replace(dst)
        return dst

    def part(self, key, name, offline=False):
        dst = self._resolve(key, offline, 256 * 1024 * 1024, materialize=True)
        r = self.index[key]
        h = r["sha256"]
        return dict(
            id=name,
            kind="file",
            file=dst.name,
            scale=r.get("meters_per_unit", 1.0),
            asset=dict(id=key[0], version=key[1], sha256=h, license=r["license"]),
        )

    def native_part(self, key, name, offline=False, *, convex=False):
        """Resolve one verified STL/OBJ as editable Engine JSON in metres.

        No paths or URLs are needed when transferring the returned scene.
        Requesting convex=True replaces the surface with its collision hull.
        """
        row = self.index[key]
        fmt = row["format"]
        if fmt not in ("stl", "obj"):
            raise ValueError("native assets currently require STL or OBJ")
        scale = float(row.get("meters_per_unit", 1.0))
        if not 0.0 < scale < float("inf"):
            raise ValueError("expected positive meters_per_unit")
        path = self._resolve(key, offline, 32 * 1024 * 1024, materialize=False)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("asset changed during load")
        from ._native import decode_mesh
        vertices, faces = decode_mesh(data, fmt, [scale]*3, convex=convex)
        return dict(id=name, kind="mesh", vertices=vertices, faces=faces,
                    asset=dict(id=key[0], version=key[1], sha256=row["sha256"],
                               license=row["license"], meters_per_unit=scale,
                               geometry="convex_hull" if convex else "surface"))
