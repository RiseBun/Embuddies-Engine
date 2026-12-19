import argparse, json
from pathlib import Path
from .scene import compile_scene


def main():
    parser = argparse.ArgumentParser(prog="emb-engine")
    sub = parser.add_subparsers(dest="op", required=True)
    c = sub.add_parser("compile")
    c.add_argument("scene", type=Path)
    c.add_argument("folder", type=Path)
    g = sub.add_parser("generate")
    g.add_argument("scene", type=Path)
    g.add_argument("folder", type=Path)
    g.add_argument("--count", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("collect")
    r.add_argument("folder", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--episodes", type=int, default=3)
    r.add_argument("--seed", type=int, default=0)
    train = sub.add_parser(
        "train",
        help="generate a family and train position tracking, or supply MJCF files",
    )
    train.add_argument("out", type=Path)
    train.add_argument("--mode", choices=["ppo", "bc"], default="ppo")
    train.add_argument("--updates", type=int, default=240)
    train.add_argument("--dof", type=int, default=3)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    train.add_argument("--worlds", type=int, help="parallel Rust CPU worlds (1..256)")
    train.add_argument("--train", type=Path, nargs="+")
    train.add_argument("--test-xml", type=Path)
    train.add_argument("--warp-worlds", type=int, default=0)
    train.add_argument("--independent", action="store_true", help="Rust articulated tracking from JSON, no contacts")
    train.add_argument("--contacts", action="store_true", help="Rust box/sphere contact tracking with Engine JSON")
    a = parser.parse_args()
    if a.op == "train":
        from .learn import run

        args = vars(a)
        args.pop("op")
        return run(**args)
    if a.op == "compile":
        compile_scene(json.loads(a.scene.read_text()), a.folder, a.scene.parent)
    elif a.op == "generate":
        from .generate import generate
        generate(
            json.loads(a.scene.read_text()), a.folder, a.count, a.seed, a.scene.parent
        )
    else:
        from .dataset import collect
        collect(a.folder, a.out, a.episodes, a.seed)


if __name__ == "__main__":
    main()
