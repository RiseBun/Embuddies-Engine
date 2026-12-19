"""Deterministic convex authoring stress test; reject unstable inputs explicitly."""
from collections import Counter
import numpy as np
from embuddies import _native
from embuddies.dynamics import local_mesh


def stress(seed, count):
    rng=np.random.default_rng(seed)
    counts=Counter()
    for _ in range(count):
        pts=rng.normal(size=(rng.integers(5,16),3))
        v,f=_native.convex_hull(pts.tolist())
        source=dict(kind="mesh",vertices=v,faces=f)
        original=_native.mesh_moments((v,f))[0]
        try:
            m=local_mesh(dict(kind="bevel",source=source,radius=.01,segments=2))
        except ValueError as ex:
            if not str(ex).startswith(("bevel radius collapses","unstable bevel facets")):
                raise
            counts[str(ex)]+=1
            continue
        assert 0<_native.mesh_moments(m)[0]<original
        assert len(_native.convex_cells(m))==1
        counts['passed']+=1
    print(seed,counts)
    assert counts['passed']>=.95*count


if __name__=="__main__":
    stress(2026,150)
    stress(713509,1000)
    stress(42531,1000)
