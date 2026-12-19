"""Paired training sanity check, not a generalization or robot benchmark."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from embuddies.learn import run


def verify(output):
    report = {"gpu":torch.cuda.get_device_name(), "tasks":[]}
    with TemporaryDirectory() as tmp:
        for mode,contacts,worlds,updates in [("ppo",False,256,32),("bc",True,32,4)]:
            rows=[]
            for host in (True,False):
                folder=Path(tmp)/f"{mode}-{host}"
                torch.cuda.synchronize()
                start=perf_counter()
                run(folder,3,updates,7,mode,"cuda",worlds=worlds,
                    cuda_physics=True,contacts=contacts,host_exchange=host)
                torch.cuda.synchronize()
                r=json.loads((folder/"report.json").read_bytes())
                r["elapsed_s"]=perf_counter()-start
                assert r["exchange"]==("host" if host else "resident")
                assert r["contacts"]==contacts and r["steps"]==worlds*32*updates
                if not host:
                    buffers=r["training_buffers"]
                    assert buffers["steps"]==updates*320 and buffers["resets"]==updates
                    assert buffers["status_bytes"]==updates*33*4
                assert r["after"]["mae"]<r["before"]["mae"],r
                rows.append(r)
            assert rows[0]["before"]==rows[1]["before"]
            assert rows[0]["eval_sha256"]==rows[1]["eval_sha256"]
            report["tasks"].append(rows)
    output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print("TRAINING_OK", report["gpu"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    verify(parser.parse_args().output)
