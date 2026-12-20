"""Compare the standalone Rust articulated mass operator to MuJoCo 3.3.1."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import mujoco as mj
import numpy as np

from compare_kernel import reference, axis, link, X, Y, Z


def mechanism(n, width):
    bodies = []

    def visit(i, parent):
        if i >= n:
            return
        key = f"node{i}"
        joint = axis([X, Y, Z][i % 3], i % 5 == 2)
        bodies.append(link(key, [.11, .03, .02], [joint], parent, [.02, -.03, .015]))
        for child in range(i*width+1, min((i+1)*width+1, n)):
            visit(child, key)

    visit(0, None)
    return dict(dt=.001, bodies=bodies)


def run(exe, root):
    rng = np.random.default_rng(912)
    source, query = root/"tree.json", root/"query.json"
    errors = dict(matrix=0., multiply=0., solve=0., solve_half=0.)
    count = 0
    for n in (1, 7, 12, 32, 64):
        for width in (1, 2, 4):
            scene = mechanism(n, width)
            source.write_text(json.dumps(scene))
            model, data = reference(scene)
            for _ in range(3):
                data.qpos[:] = rng.uniform(-.5, .5, n)
                mj.mj_forward(model, data)
                mass = np.empty((n, n))
                mj.mj_fullM(model, mass, data.qM)
                x = rng.normal(size=(5, n))
                solution = np.empty_like(x)
                half = np.empty_like(x)
                mj.mj_solveM(model, data, solution, x)
                mj.mj_solveM2(model, data, half, x, np.sqrt(data.qLDiagInv))
                query.write_text(json.dumps(dict(q=data.qpos.tolist(), vectors=x.tolist())))
                result = json.loads(subprocess.check_output([exe, "inertia", source, query]))
                assert result["joints"] == [b["id"] for b in scene["bodies"]]
                assert len(result["lower"]) == model.nM
                actual = np.zeros_like(mass)
                for i, j, value in result["lower"]:
                    actual[i, j] = actual[j, i] = value
                for key, expected in dict(matrix=mass, multiply=x@mass, solve=solution, solve_half=half).items():
                    value = actual if key == "matrix" else np.array([r[key] for r in result["results"]])
                    np.testing.assert_allclose(value, expected, atol=1e-8, rtol=1e-9)
                    errors[key] = max(errors[key], float(abs(value-expected).max()))
                count += 1
    for bad in [dict(q=[]), dict(vectors=[[0.]]), dict(vector=[])]:
        query.write_text(json.dumps(bad))
        result = subprocess.run([exe, "inertia", source, query], capture_output=True)
        assert result.returncode == 2 and not result.stdout
    print(json.dumps(dict(comparisons=count, vectors=5*count, max_abs=errors)))


if __name__ == "__main__":
    assert mj.__version__ == "3.3.1"
    with tempfile.TemporaryDirectory() as folder:
        run(Path(sys.argv[1]).resolve(), Path(folder))
