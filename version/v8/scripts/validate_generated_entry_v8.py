"""Independent translation checks for trusted, straight-line checked entries.

Read the circuit and individual maps directly. Never consume call IR, generated
registry, planner validation flags or compiler dispatch helpers. Compiles and
executes the supplied C with recording substitutes. Use trusted artifacts only.
"""

import argparse
import json
import html
import hashlib
import math
import subprocess
import tempfile
from pathlib import Path

V8 = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def expectations(graph):
    rules = graph.get("required_numerical_contracts", {})
    shared = load(V8 / "circuits/shared/numerical_operations.json")
    maps = [
        load(path)
        for path in (V8 / "kernel_maps").glob("*.json")
        if path.name not in {"KERNEL_REGISTRY.json", "kernel_bindings.json", "kernel_bindings.overlay.json"}
    ]
    for block_name in graph["sequence"]:
        block = graph["block_types"][block_name]
        for section in block["sequence"]:
            items = block[section]
            if isinstance(items, dict):
                require(
                    items.get("type") == "dense" and "ops_by_kind" not in items,
                    "structure: unsupported loop or conditional",
                )
                items = items["ops"]
            for node in items:
                op = node["op"]
                require(
                    "when" not in node and node.get("returns_status") is True,
                    "structure: unsupported conditional or unchecked call",
                )
                choices = [rule for rule in rules.values() if op in rule["template_ops"]]
                if op in shared and shared[op] not in choices:
                    choices.append(shared[op])
                require(
                    len(choices) == 1 and "selector" not in choices[0],
                    f"structure: {op} needs one unconditional arithmetic contract",
                )
                rule = choices[0]
                cid = rule["phases"]["prefill"]["contract_id"]
                matches = [
                    m
                    for m in maps
                    if m.get("op") == rule["op"]
                    and m.get("operation_interface") == rule["operation_interface"]
                    and any(
                        c["contract_id"] == cid
                        and c["function"] == m["impl"]["function"]
                        and "prefill" in c["phases"]
                        and c["status"] == "validated"
                        for c in m.get("numerical_capabilities", [])
                    )
                ]
                require(
                    len(matches) == 1,
                    f"structure: {node['id']} expected one validated provider for {cid}, found {len(matches)}",
                )
                provider = matches[0]
                require(
                    node.get("kernel", provider["id"]) == provider["id"],
                    f"structure: conflicting pin on {op}",
                )
                yield node, provider, cid


def walk(node):
    yield node
    for item in node.get("inner", []):
        yield from walk(item)


def structural_check(path, entry, expected):
    tree = json.loads(
        subprocess.check_output(
            ["clang", "-std=c11", "-fsyntax-only", "-Xclang", "-ast-dump=json", str(path)]
        )
    )
    bodies = [
        b
        for fn in tree["inner"]
        if fn.get("kind") == "FunctionDecl" and fn["name"] == entry
        for b in fn.get("inner", [])
        if b["kind"] == "CompoundStmt"
    ]
    require(len(bodies) == 1, "structure: missing or duplicate entry")
    body = bodies[0]
    calls = []
    for stmt in body["inner"]:
        if (
            stmt["kind"] == "BinaryOperator"
            and stmt["opcode"] == "="
            and stmt["inner"][1]["kind"] == "CallExpr"
        ):
            call = stmt["inner"][1]
            refs = [r["referencedDecl"] for r in walk(call["inner"][0]) if r["kind"] == "DeclRefExpr"]
            require(len(refs) == 1 and refs[0]["kind"] == "FunctionDecl", "structure: indirect call")
            calls.append(refs[0]["name"])
    require(
        sum(n["kind"] == "CallExpr" for n in walk(body)) == len(calls),
        "structure: nested or conditional calls",
    )
    require(
        not any(
            n["kind"] in {"ForStmt", "WhileStmt", "DoStmt", "GotoStmt", "SwitchStmt"} for n in walk(body)
        ),
        "structure: unsupported control flow",
    )
    for i, (_, provider, _) in enumerate(expected):
        actual = calls[i] if i < len(calls) else "<missing>"
        require(
            actual == provider["impl"]["function"],
            f"structure: call {i} expected {provider['impl']['function']}, got {actual}",
        )
    require(len(calls) == len(expected), "structure: unexpected extra calls")


def verify_memory(graph, memory, expected):
    """Recompute dense spans from port dimensions, independently of assigned offsets."""
    arena = memory["arena"]["total_size"]
    require(type(arena) is int and 0 < arena <= 2**40, "memory: unsupported arena extent")
    regions = {}
    available = set()
    for group, items in [
        ("activation", memory["activations"]["buffers"]),
        ("weight", memory["weights"]["entries"]),
    ]:
        for item in items:
            key = (group, item["name"])
            require(key not in regions, f"memory: duplicate owner {key}")
            regions[key] = item
    spans = {}
    access = {}
    arguments = []
    for node, provider, _ in expected:
        params = node["params"]
        owners = {}
        for role, section in (("input", "inputs"), ("weight", "weights"), ("output", "outputs")):
            for port in provider.get(section, []):
                name = port["name"]
                ref = node["weight_refs"][name] if role == "weight" else node["graph_slots"][section][name]
                key = ("weight" if role == "weight" else "activation", ref.removeprefix("external:"))
                label = f"{node['id']}.{name}"
                require(key in regions, f"memory: unknown owner {label} {key}")
                if role == "input":
                    if ref.startswith("external:"):
                        require(key not in available, f"memory: external input shadows producer {key}")
                    else:
                        require(key in available, f"memory: missing producer for {label}")
                if role == "output":
                    require(key not in spans, f"memory: unsupported alias or overwrite {label}")
                    available.add(key)
                shape = [dim if type(dim) is int else params[dim] for dim in port["shape"]]
                require(all(type(d) is int and d > 0 for d in shape), f"memory: invalid shape {label}")
                if role != "weight":
                    physical_shape = graph["activation_buffers"][key[1]]["shape"]
                    view = node.get("contiguous_views", {}).get(name)
                    if view is not None:
                        require(
                            role == "input"
                            and view == shape
                            and math.prod(shape) == math.prod(physical_shape),
                            f"memory: invalid contiguous view {label}",
                        )
                        shape = physical_shape
                    require(
                        shape == physical_shape,
                        f"memory: circuit shape mismatch {label}",
                    )
                region = regions[key]
                dtype = port["dtype"]
                size = {"fp32": 4, "i32": 4, "bf16": 2, "i8": 1}.get(dtype)
                block = {"iq1_s": 50, "iq2_xxs": 66, "iq3_xxs": 98, "q4_k": 144, "q6_k": 210}.get(dtype)
                if block:
                    require(role == "weight" and len(shape) == 2 and shape[-1] % 256 == 0,
                            f"memory: invalid packed shape {label}")
                    size = 1
                require(
                    size and region["dtype"].lower().replace("f32", "fp32") == dtype,
                    f"memory: dtype mismatch {label}",
                )
                physical = region.get("shape", shape)
                require(
                    (json.loads(physical) if isinstance(physical, str) else physical) == shape,
                    f"memory: layout shape mismatch {label}",
                )
                start = region["abs_offset"]
                length = math.prod(shape) * size
                if block:
                    length = math.prod(shape) // 256 * block
                    require(params["call_constants"].get(name + "_bytes") == length,
                            f"memory: inconsistent packed extent {label}")
                require(
                    type(start) is int
                    and start >= 0
                    and start % size == 0
                    and length <= region["size"] <= arena - start,
                    f"memory: bounds or alignment {label}",
                )
                spans[key] = (start, start + length)
                access.setdefault(key, []).append(
                    {"op": node["id"], "port": name, "access": "write" if role == "output" else "read"}
                )
                owners[f"{role}:{name}"] = (start, shape)
        values = []
        for arg in provider["call_abi"]["params"]:
            source = arg["source"].replace("activation:", "input:", 1)
            if source in owners:
                values.append(("pointer", owners[source][0]))
            elif source == "null":
                values.append(("null", 0))
            else:
                kind, k = source.split(":", 1)
                if kind == "const":
                    value = int(k)
                elif kind == "param":
                    value = params[k]
                elif kind == "runtime":
                    value = params["call_constants"][k]
                else:
                    raise ValueError(f"argument: unsupported {source}")
                for binding, (_, shape) in owners.items():
                    port = binding.split(":")[1]
                    if arg["name"] in (port + "_elements", port + "_stride"):
                        required = math.prod(shape) if arg["name"].endswith("_elements") else shape[-1]
                        require(value == required, f"memory: inconsistent dense extent {node['id']} {source}")
                require(type(value) in (int, float) and math.isfinite(value), "argument: non-numeric scalar")
                values.append(("scalar", value))
        arguments.append(values)
    transitions = graph.get("state_transitions", {})
    require(len(set(transitions.values())) == len(transitions), "state: shared proposed state")
    for old, new in transitions.items():
        src = ("activation", old)
        dst = ("activation", new)
        require(
            src in spans and dst in available and src not in available,
            f"state: invalid ownership {old} -> {new}",
        )
        require(
            graph["activation_buffers"][old]["shape"] == graph["activation_buffers"][new]["shape"]
            and regions[src]["dtype"] == regions[dst]["dtype"],
            f"state: incompatible buffers {old} -> {new}",
        )
        require(access[src][0]["op"] == access[dst][0]["op"], f"state: wrong producer {old} -> {new}")
    ranges = sorted((start, end, key) for key, (start, end) in spans.items())
    for (_, end, a), (start, _, b) in zip(ranges, ranges[1:]):
        require(end <= start, f"memory: overlap {a} and {b}")
    return arguments, [
        dict(name=name, kind=group, start=start, end=end, uses=access[(group, name)])
        for start, end, (group, name) in ranges
    ]


def probe(path, entry, arena, expected, arguments):
    """Link the generated translation unit with ABI probes and inject each error return."""
    code = [
        "#include <stdint.h>",
        "#include <stddef.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <sys/mman.h>",
        "static uint8_t *arena;",
        "static int step, fail;",
        f"int {entry}(uint8_t *,size_t);",
    ]
    functions = {}
    for i, (_, provider, _) in enumerate(expected):
        impl = provider["impl"]
        blocks = functions.setdefault(
            impl["function"], [impl["c_declaration"].rstrip(";") + " { switch(step) {"]
        )
        blocks.append(f"case {i}:")
        for param, (kind, value) in zip(provider["call_abi"]["params"], arguments[i], strict=True):
            name = param["name"]
            target = {"pointer": f"(uintptr_t)(arena+{value})", "null": "0", "scalar": str(value)}[kind]
            lhs = f"(uintptr_t){name}" if kind != "scalar" else name
            if type(value) is float:
                target = f"(float)({target})"
            category = "argument" if kind == "scalar" else "memory"
            blocks.append(
                f'if ({lhs} != {target}) {{fprintf(stderr,"{category}: call {i} {name} expected {value}");exit(2);}}'
            )
        blocks.append("break;")
    for blocks in functions.values():
        code.extend(
            blocks
            + [
                'default: fputs("structure: unexpected execution order",stderr);exit(3); } return ++step==fail ? -71 : 0;}'
            ]
        )
    code.append(f"""int main(void) {{
        arena=mmap(NULL,{arena}ULL,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(arena==MAP_FAILED) return 5;
        for(fail=0;fail<={len(expected)};fail++) {{
            step=0;
            int rc={entry}(arena,{arena}ULL);
            if(rc!=(fail?-71:0)||step!=(fail?fail:{len(expected)})) {{
                fprintf(stderr,"status: provider %d failed to propagate",fail);return 1;
            }}
        }}
        return 0;
    }}""")
    probe_file = path.with_name("trace.c")
    probe_file.write_text("\n".join(code))
    exe = path.with_suffix(".exe")
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-D_DEFAULT_SOURCE",
            "-O0",
            "-flto",
            "-Werror=lto-type-mismatch",
            str(path),
            str(probe_file),
            "-o",
            str(exe),
        ],
        check=True,
    )
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
    require(result.returncode == 0, result.stderr or "memory: trace process failed")


def validate_entry(graph, folder, *, layout=None, source=None):
    expected = list(expectations(graph))
    require(expected, "structure: no operations")
    memory = (load(folder / "layout.json") if layout is None else layout)["memory"]
    entry = graph["native_entry"]["function"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "entry.c"
        path_content = source if source is not None else (folder / "generated.c").read_text()
        path.write_text(path_content)
        structural_check(path, entry, expected)
        args, regions = verify_memory(graph, memory, expected)
        probe(path, entry, memory["arena"]["total_size"], expected, args)
    return dict(
        entry=entry,
        source_sha256=hashlib.sha256(path_content.encode()).hexdigest(),
        regions=regions,
        calls=[dict(id=n["id"], function=p["impl"]["function"], contract=c) for n, p, c in expected],
    )


def sanitize_entry(graph, folder, arena):
    """Recompile registered sources with Clang and run one valid initialized input."""
    root = V8.parents[1]
    expected = list(expectations(graph))
    sources = sorted(
        {str(root / name) for _, provider, _ in expected for name in provider["impl"]["sources"]}
    )
    entry = graph["native_entry"]["function"]
    size = load(folder / "layout.json")["memory"]["arena"]["total_size"]
    require(len(arena) == size, "memory: incorrect input arena length")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "driver.c"
        path.write_text(f"""#include <stdint.h>
#include <stdio.h>
static _Alignas(64) uint8_t data[{size}];
int {entry}(uint8_t *, size_t);
int main(void) {{
    if (fread(data,1,sizeof data,stdin)!=sizeof data) return 1;
    if ({entry}(data,sizeof data - 1)==0) return 2;
    if ({entry}(data,sizeof data)!=0) return 3;
    return fwrite(data,1,sizeof data,stdout)!=sizeof data;
}}
""")
        exe = path.with_suffix(".exe")
        subprocess.run(
            [
                "clang",
                "-std=gnu11",
                "-O1",
                "-g",
                "-fno-omit-frame-pointer",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
                "-ffp-contract=off",
                "-ffunction-sections",
                "-fdata-sections",
                "-Wl,--gc-sections",
                "-I",
                str(root / "include"),
                str(path),
                str(folder / "generated.c"),
                *sources,
                "-pthread",
                "-ldl",
                "-lm",
                "-o",
                str(exe),
            ],
            check=True,
        )
        result = subprocess.run(
            [str(exe)], input=bytes(arena), stdout=subprocess.PIPE, check=True, timeout=60
        )
        require(len(result.stdout) == size, "memory: missing sanitized output")
        return result.stdout


def memory_html(report):
    """Render byte intervals and the logical owner of each verified access."""
    rows = []
    for region in report["regions"]:
        uses = " &rarr; ".join(html.escape(f"{u['op']}.{u['port']} ({u['access']})") for u in region["uses"])
        start, end = region["start"], region["end"]
        rows.append(
            f"<tr><th>{html.escape(region['name'])}</th><td>{region['kind']}</td>"
            f"<td>[{start:,}, {end:,})</td><td>{end - start:,}</td><td>{uses}</td></tr>"
        )
    return f"""<!doctype html><meta charset="utf-8"><title>CKE verified ports</title>
<style>body{{font:16px system-ui;margin:4%;color:#193654}}table{{width:100%;border-collapse:collapse}}
th,td{{text-align:left;padding:12px;border-bottom:1px solid #bfd2dc;font-variant-numeric:tabular-nums}}
thead{{background:#e6f6f4}}code{{overflow-wrap:anywhere}}</style>
<h1>{html.escape(report["entry"])}</h1><p>Checked dense ports in arena address order. End offsets are exclusive.</p>
<table><thead><tr><th>Buffer</th><th>Kind</th><th>Byte range</th><th>Bytes</th><th>Access order</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table><p>Generated C SHA-256 <code>{report["source_sha256"]}</code></p>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    report = validate_entry(load(args.circuit), args.folder)
    if args.html:
        args.html.write_text(memory_html(report))
    print(json.dumps(report, indent=2))
