"""Inventory the pinned tree, including internal definitions, public APIs and fields."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tree_sitter import Language, Parser
import tree_sitter_c
import tree_sitter_cpp
from mujoco.introspect import functions
from core2_layout import PIN, ROOT, TYPES, structs

PORTS = {
    "mj_fwdActuation": "Model::drives (scalar joint subset)",
    "mj_transmission": "Model::drives (scalar joint subset)",
    "mj_instantiateEquality": "Model::rules (body and scalar subset)",
    "mj_instantiateLimit": "Model::rules (scalar subset)",
    "mj_solCG": "System::primal (dense variant)",
    "mj_solNewton": "System::primal (dense variant)",
    "mj_solPGS": "Model::contacts (pyramidal subset)",
    "mjc_PlaneCapsule": "Pair::hits", "mjc_PlaneBox": "Pair::hits",
    "mjc_PlaneCylinder": "Pair::hits", "mjc_SphereBox": "Pair::hits",
    "mjc_SphereCapsule": "Pair::hits", "mjc_PlaneConvex": "Pair::hits (vertex subset)",
    "mjc_ccd": "convex::collide (discrete single witness variant)",
    "mj_kinematics": "Model::frames (rigid subset)",
    "mj_comPos": "Model::frames (rigid subset)",
    "mj_crb": "Model::crb (dense output)",
    "mj_rne": "Model::rne (bias only)",
    "mj_comVel": "Model::rne (fused)",
    "mj_jac": "Model::jacobian (translation)",
    "mj_factorI": "Factor::new", "mj_solveLD": "Factor::solve",
    "mj_passive": "Model::eval (joint springs and damping)",
    "mj_forward": "Model::forward (subset)",
    "mj_step": "Model::step (subset)",
    "mj_Euler": "Model::step (joint damping)",
    "mj_RungeKutta": "Model::step (RK4)",
    "mj_implicit": "Model::eval (subset)",
    "mj_resetData": "Model::reset (qpos, qvel and time)",
    "mj_stateSize": "Layout::state_size", "mj_getState": "Layout::get_state",
    "mj_setState": "Layout::set_state", "mj_setKeyframe": "Layout::set_keyframe",
    "mj_integratePos": "Joints::integrate_pos", "mj_differentiatePos": "Joints::differentiate_pos",
    "mj_normalizeQuat": "Joints::normalize_quat",
}


def inventory(src):
    def git(*args):
        return subprocess.check_output(["git", "-C", src, *args], text=True).splitlines()
    assert git("rev-parse", "HEAD") == [PIN]
    assert not git("status", "--porcelain", "--", "include", "src")
    parsers = [Parser(Language(mod.language())) for mod in (tree_sitter_c, tree_sitter_cpp)]
    files, definitions, fields = [], [], []
    for entry in git("ls-tree", "-r", "HEAD", "src", "include"):
        info, name = entry.split("\t", 1)
        path = src/name
        record = dict(file=name, blob=info.split()[-1])
        files.append(record)
        if path.suffix not in (".c", ".cc", ".h", ".inc"):
            continue
        data = path.read_bytes().replace(b"\r\n", b"\n")
        cpp = path.suffix == ".cc" or name.startswith(("src/user/", "src/xml/", "src/cc/"))
        root = parsers[int(cpp)].parse(data).root_node
        record["parser_recovery"] = root.has_error
        stack = [root]
        while stack:
            node = stack.pop()
            if node.type != "function_definition":
                stack.extend(reversed(node.named_children))
                continue
            decl = node.child_by_field_name("declarator")
            while decl and decl.child_by_field_name("declarator"):
                decl = decl.child_by_field_name("declarator")
            key = decl.text.decode() if decl else "?"
            definitions.append([name, node.start_point.row+1, key,
                                hashlib.sha256(node.text).hexdigest(), PORTS.get(key)])
    def visit(record, prefix):
        for field in record.fields:
            if not hasattr(field, "name"):
                visit(field, prefix)
                continue
            name = prefix+"."+field.name
            if hasattr(field.type, "fields"):
                visit(field.type, name)
            else:
                fields.append([name, str(field.type), prefix.split(".")[0] in TYPES])
    for key, record in structs.STRUCTS.items():
        visit(record, key)
    return dict(commit=PIN, files=files, definitions=definitions, fields=fields,
                api={k: PORTS.get(k) for k in sorted(functions.FUNCTIONS)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    data = inventory(p.parse_args().source)
    print({k: len(v) for k,v in data.items() if k != "commit"})
    (ROOT/"docs/core2-inventory.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1)+"\n", encoding="utf8", newline="\n")
