import argparse, json
from pathlib import Path
from .scene import compile_scene


def main():
    parser = argparse.ArgumentParser(prog="emb-engine")
    sub = parser.add_subparsers(dest="op", required=True)
    demo = sub.add_parser("native-demo", help="record an example RGB-D trajectory")
    demo.add_argument("out",type=Path)
    sub.add_parser("doctor")
    packer = sub.add_parser("pack", help="convert a complete native episodes directory to HDF5")
    packer.add_argument("folder",type=Path)
    packer.add_argument("out",type=Path)
    record = sub.add_parser("record", help="Engine JSON and JSON control rows to native HDF5")
    record.add_argument("scene",type=Path)
    record.add_argument("actions",type=Path)
    record.add_argument("out",type=Path)
    record.add_argument("--stride",type=int,default=1)
    c = sub.add_parser("compile")
    c.add_argument("scene", type=Path)
    c.add_argument("folder", type=Path)
    g = sub.add_parser("generate")
    g.add_argument("scene", type=Path)
    g.add_argument("folder", type=Path)
    g.add_argument("--count", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--backend", choices=["rust", "mujoco"], default="rust")
    g.add_argument("--attempts", type=int, default=20)
    r = sub.add_parser("collect")
    r.add_argument("--backend", choices=["auto", "rust", "mujoco"], default="auto")
    r.add_argument("--shooting", action="store_true", help="compare eight position paths per control step on Rust CPU")
    r.add_argument("--no-render", action="store_true")
    r.add_argument("folder", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--episodes", type=int, default=3)
    r.add_argument("--seed", type=int, default=0)
    train = sub.add_parser(
        "train",
        help="generate a family and train position tracking, or supply MJCF files",
    )
    train.add_argument("out", type=Path)
    train.add_argument("--mode", choices=["ppo", "bc","rust_ppo"], default="ppo")
    train.add_argument("--updates", type=int, default=240)
    train.add_argument("--dof", type=int, default=3)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    train.add_argument("--worlds", type=int, help="parallel Rust worlds (CPU 1..256, CUDA 1..4096)")
    train.add_argument("--train", type=Path, nargs="+")
    train.add_argument("--test-xml", type=Path)
    train.add_argument("--warp-worlds", type=int, default=0)
    train.add_argument("--curriculum",action="store_true",help="Rust adaptive goals and randomized drive calibration")
    train.add_argument("--host-exchange",action="store_true",help="force legacy host staging for CUDA training comparisons")
    train.add_argument("--cuda-physics",action="store_true",help="Rust CUDA joint tracking, combine with --contacts for rigid contact")
    train.add_argument("--independent", action="store_true", help="Rust articulated tracking from JSON, no contacts")
    train.add_argument("--contacts", action="store_true", help="Rust rigid contact tracking with Engine JSON")
    a = parser.parse_args()
    if a.op == "native-demo":
        from .native_demo import demo as generate_demo
        return generate_demo(a.out)
    if a.op == "doctor":
        from . import _native
        print(json.dumps(dict(rust=True, cuda_compiled=_native.HAS_CUDA_KERNEL, reference_compiled=_native.HAS_MUJOCO,
                              module=_native.__file__)))
        return
    if a.op == "record":
        from .record import record as capture
        print(capture(a.scene, json.loads(a.actions.read_bytes()), a.out, stride=a.stride))
        return
    if a.op == "train":
        if a.mode=="rust_ppo":
            from .rust_ppo import run
        else:
            from .learn import run

        args = vars(a)
        args.pop("op")
        run(**args)
        return
    if a.op == "pack":
        from .episodes import pack
        pack(a.folder,a.out)
        return
    if a.op == "compile":
        compile_scene(json.loads(a.scene.read_text()), a.folder, a.scene.parent)
    elif a.op == "generate":
        from .generate import generate
        generate(
            json.loads(a.scene.read_text()), a.folder, a.count, a.seed, a.scene.parent, a.attempts, backend=a.backend
        )
    else:
        from .dataset import collect
        options = {"policy": "shooting"} if a.shooting else {}
        collect(a.folder, a.out, a.episodes, a.seed, render=not a.no_render, backend=a.backend, **options)


if __name__ == "__main__":
    main()
