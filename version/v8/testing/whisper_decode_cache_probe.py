"""Exercise the emitted Whisper FP32 decode cache arguments on a tiny trusted fixture."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
from audit_checked_entry_v8 import source_expr, walk


INCLUDES = ["-I" + str(ROOT / "include"), "-I" + str(ROOT / "version/v8/src")]


def decode_cache_calls(source_path, layers):
    """Return the ordered operands of direct store/read calls in ordinary decode."""
    dump = subprocess.check_output([
        "clang", "-std=gnu11", *INCLUDES, "-fsyntax-only", "-Xclang", "-ast-dump=json",
        "-Xclang", "-ast-dump-filter=ck_decode", str(source_path),
    ], text=True).strip()
    bodies = []
    decoder = json.JSONDecoder()
    while dump:
        node, end = decoder.raw_decode(dump)
        if node.get("name") == "ck_decode":
            bodies.extend(n for n in node.get("inner", []) if n["kind"] == "CompoundStmt")
        dump = dump[end:].lstrip()
    if len(bodies) != 1:
        raise ValueError("Whisper decode: expected one ck_decode definition")

    store = "kv_cache_store"
    attention = "attention_forward_decode_head_major_gqa_flash"
    direct = {id(stmt) for stmt in bodies[0]["inner"]}
    calls = []
    for node in walk(bodies[0]):
        if node["kind"] == "CallExpr":
            callee, *args = node["inner"]
            refs = [n["referencedDecl"].get("name") for n in walk(callee) if n["kind"] == "DeclRefExpr"]
            if refs in ([store], [attention]):
                if id(node) not in direct:
                    raise ValueError(f"Whisper decode: unsupported conditional or nested {refs[0]} call")
                calls.append((refs[0], args))
    if [name for name, _ in calls] != [store, attention] * layers:
        raise ValueError("Whisper decode: expected cache store then attention once per layer")

    return [args for _, args in calls]


def check_cache_calls(source_path, folder, *, layers, heads, capacity, width):
    """Evaluate the emitted address expressions with independent fixture geometry."""
    source = source_path.read_bytes()
    calls = [[source_expr(source, arg) for arg in args] for args in decode_cache_calls(source_path, layers)]
    # The fixture's physical layout is layer, K/V plane, head, position, feature.
    # Use its independent geometry so matching but jointly wrong read/write addresses fail.
    stride = heads * capacity * width
    checks = []
    for layer in range(layers):
        write, read = calls[2 * layer:2 * layer + 2]
        for port, expr, expected in [
            ("store.k", write[0], f"cache + {2*layer*stride}"),
            ("store.v", write[1], f"cache + {(2*layer+1)*stride}"),
            ("store.pos", write[5], "pos"),
            ("attention.k", read[1], f"cache + {2*layer*stride}"),
            ("attention.v", read[2], f"cache + {(2*layer+1)*stride}"),
            ("attention.valid_tokens", read[6], "pos + 1"),
        ]:
            checks.append(f'if (({expr}) != ({expected})) {{ '
                          f'fprintf(stderr, "Whisper decode layer {layer} {port} at pos %d\\n", pos); return 1; }}')
    probe = folder / "check_cache_args.c"
    probe.write_text(f'''#include "{source_path.name}"
int main(void) {{
    static float cache[{2*layers*stride}];
    CKModel storage = {{0}};
    CKModel *model = &storage;
    model->kv_cache = cache;
    for (int pos = 0; pos < {capacity}; ++pos) {{
        model->pos = pos;
        {chr(10).join(checks)}
    }}
    return 0;
}}
''')
    binary = folder / "check_cache_args"
    subprocess.run(["clang", "-std=gnu11", *INCLUDES, "-I"+str(source_path.parent),
                    "-ffunction-sections", "-fdata-sections", str(probe), "-Wl,--gc-sections",
                    "-lm", "-o", str(binary)], check=True)
    result = subprocess.run([binary], capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"Whisper cache probe exited {result.returncode}")
