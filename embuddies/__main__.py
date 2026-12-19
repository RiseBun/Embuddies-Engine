import argparse, json
from pathlib import Path
from .scene import compile_scene
from .generate import generate
from .dataset import collect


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
    a = parser.parse_args()
    if a.op == "compile":
        compile_scene(json.loads(a.scene.read_text()), a.folder, a.scene.parent)
    elif a.op == "generate":
        generate(
            json.loads(a.scene.read_text()), a.folder, a.count, a.seed, a.scene.parent
        )
    else:
        collect(a.folder, a.out, a.episodes, a.seed)


if __name__ == "__main__":
    main()
