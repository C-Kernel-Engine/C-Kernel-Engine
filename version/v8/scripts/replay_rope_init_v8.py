"""Compile and execute the generated cache initializer for a trusted circuit fixture."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from version.v8.dsl_compiler.initialization import generate_init_ops
from version.v8.dsl_compiler.ir_lower_2 import load_kernel_call_abis
from version.v8.dsl_compiler.ir_lower_3 import generate_init_ir_lower_3

ROOT = Path(__file__).resolve().parents[3]


def replay(tmp_path, manifest, config):
    ops = generate_init_ops(manifest, config)
    ir = {"ops": ops, "config": config}
    op = generate_init_ir_lower_3(ir, {})["operations"][0]
    name = ops[0]["kernel"]
    abi = load_kernel_call_abis(legacy_bindings={})[name]
    path = ROOT / "version/v8/kernel_maps" / abi["source_file"]
    provider = json.loads(path.read_text())
    if (provider["op"] not in ("rope_init", "yarn_rope_init") or op["op"] != provider["op"]
            or op["function"] != provider["impl"]["function"]
            or provider["id"] != name or not op["function"].isidentifier()
            or [a["name"] for a in op["args"]] != [a["name"] for a in provider["call_abi"]["params"]]):
        raise ValueError("RoPE call disagrees with kernel map")
    length = int(config["context_length"])
    rotary = int(config["rotary_dim"])
    head = int(config["head_dim"])
    size = length * rotary
    if not (0 < rotary <= head and rotary % 2 == 0 and 0 < size <= 1048576):
        raise ValueError("invalid bounded cache size")
    args = ", ".join(arg["expr"] for arg in op["args"])
    code = tmp_path / "init.c"
    code.write_text(f"""
#include <stdio.h>
#include "ckernel_engine.h"
enum {{ MAX_SEQ_LEN={length}, HEAD_DIM={head}, ROTARY_DIM={rotary}, A_ROPE_CACHE=0 }};
int main(void) {{
    struct model {{ float bump[{size}]; }};
    static struct model model;
    struct model *g_model = &model;
    {op['function']}({args});
    for (int i=0;i<{size};i++) printf("%.9g ", model.bump[i]);
}}
""")
    exe = tmp_path / "init"
    subprocess.run(["cc", "-Iinclude", "-ffunction-sections", "-Wl,--gc-sections", str(code),
                    *provider["impl"]["sources"], "-lm", "-o", str(exe)], cwd=ROOT, check=True)
    values = list(map(float, subprocess.check_output([exe]).split()))
    if len(values) != size:
        raise ValueError("incomplete generated RoPE cache")
    identity = hashlib.sha256(exe.read_bytes()).hexdigest()
    op["call_abi"] = {"kernel_id": name, "source_file": path.name}
    plan = {"entry": {"function": "main"}, "mode": "init", "operations": [op]}
    sys.audit("cke.init.replayed", manifest["template"], plan, {name: provider}, identity)
    return values
