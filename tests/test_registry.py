"""Offline integration using a private one-shot TLS fixture and a generated mesh."""

import ssl, threading, subprocess, unittest, tempfile, hashlib, json, os, shutil
from pathlib import Path
from functools import partial
from unittest.mock import patch
from http.server import HTTPServer, SimpleHTTPRequestHandler
import trimesh
from embuddies.assets import Catalog


class RegistryTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("openssl"), "needs openssl CLI")
    def test_https(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cert = root / "public.crt"
            key = root / "test.key"
            # Use a self-contained fixture even if OpenSSL has no system config.
            config = root / "request.cnf"
            config.write_text("[req]\ndistinguished_name=dn\n[dn]\n", encoding="ascii")
            subprocess.run(
                [
                    "openssl",
                    "req",
                    "-config",
                    str(config),
                    "-x509",
                    "-newkey",
                    "rsa:2048",
                    "-nodes",
                    "-keyout",
                    str(key),
                    "-out",
                    str(cert),
                    "-days",
                    "1",
                    "-subj",
                    "/CN=localhost",
                    "-addext",
                    "subjectAltName=IP:127.0.0.1",
                ],
                check=True,
                capture_output=True,
            )
            public = root / "registry"
            public.mkdir()
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(cert, key)
            with HTTPServer(
                ("127.0.0.1", 0),
                partial(SimpleHTTPRequestHandler, directory=str(public)),
            ) as server:
                server.socket = ctx.wrap_socket(server.socket, server_side=True)
                base = f"https://127.0.0.1:{server.server_port}/"
                blob = trimesh.creation.icosphere().export(file_type="stl")
                (public / "mesh.stl").write_bytes(blob)
                index = json.dumps(
                    {
                        "assets": [
                            dict(
                                id="sample",
                                version="1",
                                license="fixture",
                                url=base + "mesh.stl",
                                format="stl",
                                sha256=hashlib.sha256(blob).hexdigest(),
                                tags=["round"],
                            )
                        ]
                    }
                ).encode()
                (public / "catalog.json").write_bytes(index)
                worker = threading.Thread(target=server.serve_forever, daemon=True)
                worker.start()
                try:
                    with patch.dict(
                        os.environ,
                        SSL_CERT_FILE=str(cert),
                        NO_PROXY="127.0.0.1",
                        no_proxy="127.0.0.1",
                    ):
                        catalog = Catalog.remote(
                            root / "cache",
                            base + "catalog.json",
                            hashlib.sha256(index).hexdigest(),
                        )
                        selected = catalog.search("round")[0]
                        part = catalog.part(selected, "shape")
                finally:
                    server.shutdown()
                    worker.join()
            self.assertEqual(part, catalog.part(selected, "shape", offline=True))
