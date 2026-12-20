"""Check the standalone Rust Core 2.0 entry point against MuJoCo 3.3.1."""
import argparse
import json
import subprocess
import numpy as np
import mujoco as mj

XML = """<mujoco>
<size nuserdata="5"/>
<worldbody>
<body name="a"><freejoint/><geom size=".1"/></body>
<body name="b"><joint type="ball"/><geom size=".1"/></body>
<body><joint name="j"/><joint type="slide"/><geom size=".1"/></body>
<body mocap="true"/>
</worldbody>
<equality><weld body1="a" body2="b"/></equality>
<actuator><general joint="j" dyntype="filter" dynprm=".1"/></actuator>
</mujoco>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("exe")
    p.add_argument("--export")
    args = p.parse_args()
    assert mj.__version__ == '3.3.1'
    m = mj.MjModel.from_xml_string(XML)
    d = mj.MjData(m)
    dims = [m.nq, m.nv, m.na, m.nu, m.nbody, m.neq, m.nmocap, m.nuserdata, m.npluginstate]
    rng = np.random.default_rng(2026)
    mask = int(mj.mjtState.mjSTATE_INTEGRATION)
    source = np.arange(mj.mj_stateSize(m, mask), dtype=float) + .25
    target = source.copy()
    mj.mj_setState(m, d, source, mask)
    mj.mj_getState(m, d, source, mask)
    requests, refs = [], []
    for bits in range(mask+1):
        mj.mj_setState(m, d, source, mask)
        packed = np.empty(mj.mj_stateSize(m, bits))
        mj.mj_getState(m, d, packed, bits)
        changes = packed + 1.5
        mj.mj_setState(m, d, changes, bits)
        mj.mj_getState(m, d, target, mask)
        mj.mj_getState(m, d, packed, bits)
        requests.append(dict(op="state", dimensions=dims, mask=bits, full=source.tolist(), set=changes.tolist()))
        refs.append(dict(size=len(packed), state=packed.tolist(), full=target.tolist()))
    for i in range(256):
        dt = [-.013, .001, .4, 3.][i % 4]
        q = rng.standard_normal(m.nq)
        v = rng.standard_normal(m.nv)
        if i == 0:
            q.fill(0)
            v.fill(0)
        requests.append(dict(op="position", types=m.jnt_type.tolist(), qpos=q.tolist(), qvel=v.tolist(), dt=dt))
        end = q.copy()
        mj.mj_integratePos(m, end, v, dt)
        mj.mj_normalizeQuat(m, q)
        mj.mj_differentiatePos(m, v, dt, q, end)
        refs.append(dict(normalized=q.tolist(), integrated=end.tolist(), velocity=v.tolist()))
    data = ''.join(json.dumps(x, separators=(',', ':'))+'\n' for x in requests)
    actual = subprocess.check_output([args.exe, "core2"], input=data, text=True, timeout=90).splitlines()
    assert len(actual) == len(refs)
    peak = 0.
    for i, (line, ref) in enumerate(zip(actual, refs)):
        row = json.loads(line)
        if i <= mask:
            assert row == ref, i
        else:
            for key in ref:
                err = np.max(abs(np.array(row[key])-ref[key]))
                assert err < 1e-10, (i, key, err)
                peak = max(err, peak)
    print("state masks", mask+1, "mixed poses", len(refs)-mask-1, "peak", peak)
    if args.export:
        import gzip
        with gzip.open(args.export, 'wt') as f:
            json.dump([requests, refs], f, separators=(',', ':'))


if __name__ == "__main__":
    main()
