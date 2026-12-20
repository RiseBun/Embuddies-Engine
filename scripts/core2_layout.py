"""Generate the pinned Rust ABI and verify it against compiled C headers."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import mujoco
from mujoco.introspect import structs, enums

PIN = "a209134315dda126a714529bfa80f7478902644d"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"engine/crates/emb-core2/src/abi.rs"
TYPES = ["mjOption", "mjVisual", "mjStatistic", "mjModel", "mjContact",
         "mjWarningStat", "mjTimerStat", "mjSolverStat", "mjData"]
RENAME = {"char": "core::ffi::c_char", "float": "f32", "mjtNum": "f64",
          "mjtByte": "u8", "int": "i32", "void": "core::ffi::c_void",
          "uintptr_t": "usize", "size_t": "usize", "uint64_t": "u64"}


def generate(source, compiler):
    assert mujoco.__version__ == "3.3.1"
    assert subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() == PIN
    rs = ["// Copyright 2021 DeepMind Technologies Limited. Apache-2.0.",
          "// Generated Rust translation of MuJoCo 3.3.1 declarations by scripts/core2_layout.py.",
          "#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]"]
    c = ["#include <stddef.h>", "#include <stdio.h>", "#include <mujoco/mujoco.h>", "int main(void){"]
    checks = []

    def check(expr, rust):
        c.append('printf("%llu\\n",(unsigned long long)('+expr+'));')
        checks.append(rust)

    def record(name, decl, root, prefix=""):
        fields = []
        for field in decl.fields:
            key = field.name
            ident = "r#"+key if key in ("type", "ref", "move", "box", "loop") else key
            if hasattr(field.type, "fields"):
                ty = name+"_"+key
                record(ty, field.type, root, prefix+key+".")
            else:
                raw = str(field.type).split()
                ty = RENAME.get(raw[0], raw[0])
                for part in reversed(raw[1:]):
                    ty = "*mut "+ty if part == "*" else "["+ty+";"+part.strip("[]")+"]"
            fields.append(f"pub {ident}: {ty},")
            path = prefix+key
            check(f"offsetof({root},{path})", f"core::mem::offset_of!({root},{prefix}{ident})")
            check(f"sizeof((({root}*)0)->{path})", f"core::mem::size_of::<{ty}>()")
        rs.extend(["#[repr(C)]", "pub struct "+name+" {", *fields, "}"])

    for name in TYPES:
        check(f"sizeof({name})", f"core::mem::size_of::<{name}>()")
        check(f"_Alignof({name})", f"core::mem::align_of::<{name}>()")
        record(name, structs.STRUCTS[name], name)
    for name, enum in enums.ENUMS.items():
        rs.append("pub mod "+name+" {")
        for k, v in enum.values.items():
            rs.append(f"pub const {k}: i32 = {v};")
            check(k, f"mjt_enum_placeholder::{k}".replace("mjt_enum_placeholder",name)+" as u64")
        rs.append("}")
    c.append("return 0;}")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)/"probe.c"
        src.write_text("\n".join(c))
        exe = Path(tmp)/"probe.exe"
        cmd = [compiler] + (["cc"] if Path(compiler).stem == "zig" else [])
        subprocess.run([*cmd, "-std=c11", "-I", source/"include", src, "-o", exe], check=True)
        values = subprocess.check_output([exe], text=True).splitlines()
    assert len(values) == len(checks)
    for i, (expr, value) in enumerate(zip(checks, values)):
        if i % 32 == 0:
            if i:
                rs.append("}")
            rs.extend(['#[cfg(all(test,target_pointer_width="64"))]', "#[test]", "fn official_headers_"+str(i)+"(){"])
        rs.append(f"assert_eq!(({expr}) as u64,{value}u64);")
    rs.append("}")
    OUT.write_text("\n".join(rs)+"\n",encoding="utf8",newline="\n")
    subprocess.run(["rustfmt","--edition","2021",OUT],check=True)
    print(len(values), "layout and constant checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("--cc",default="cc")
    args = parser.parse_args()
    generate(args.source.resolve(),args.cc)
