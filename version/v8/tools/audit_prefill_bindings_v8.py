"""Inspect direct FP32 activation inputs in trusted generated v8 prefill C.
Run from the matching CKE checkout with an explicit list of expected provider IDs.
No lowered call IR, source comments or runtime execution are used.
"""
import argparse
import collections
import json
from pathlib import Path
import shutil
import subprocess

ENTRIES = ("ck_prefill_range", "ck_prefill_from_embedded_range")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def walk(node):
    yield node
    for child in node.get("inner", []):
        yield from walk(child)


def unwrap(node):
    while node.get("kind") in {"ParenExpr", "ImplicitCastExpr"}:
        require(node.get("castKind") in (None, "LValueToRValue", "FunctionToPointerDecay"),
                "unsupported conversion")
        node, = node["inner"]
    return node


def constant(node):
    while node.get("kind") in {"ParenExpr", "ImplicitCastExpr"}:
        require(node.get("castKind") in (None, "IntegralCast"), "unsupported constant cast")
        node, = node["inner"]
    if node["kind"] == "IntegerLiteral":
        return int(node["value"])
    require(node.get("opcode") == "+", "unsupported arena offset")
    return sum(constant(n) for n in node["inner"])


def offset(arg, parameter, pointer="const float *"):
    arg = unwrap(arg)
    require(arg["kind"] == "CStyleCastExpr" and arg.get("castKind") == "BitCast"
            and arg["type"]["qualType"] == pointer, "unexpected pointer type")
    add = unwrap(arg["inner"][0])
    require(add.get("opcode") == "+" and add["type"]["qualType"] == "uint8_t *",
            "expected byte-addressed arena")
    base, value = map(unwrap, add["inner"])
    require(base.get("kind") == "MemberExpr" and base.get("name") == "bump"
            and unwrap(base["inner"][0])["referencedDecl"]["id"] == parameter,
            "unexpected pointer base")
    return constant(value)


def actual(source, entry, functions):
    raw = subprocess.check_output([
        shutil.which("clang") or "clang-21", "-std=c11", "-march=native", "-DCK_TARGET_X86=1", "-Iinclude",
        "-Iversion/v8/src", "-fsyntax-only", "-Xclang", "-ast-dump=json", "-Xclang",
        "-ast-dump-filter=" + entry, str(source)])
    root = json.loads(raw)
    require(root["kind"] == "FunctionDecl" and root["name"] == entry, "wrong C entry")
    body, = [x for x in root["inner"] if x["kind"] == "CompoundStmt"]
    model = next(x["id"] for x in root["inner"] if x["kind"] == "ParmVarDecl")
    for call in walk(body):
        if call.get("kind") != "CallExpr":
            continue
        fn, *args = call["inner"]
        ref = unwrap(fn).get("referencedDecl", {})
        if ref.get("name") in functions:
            require(ref["kind"] == "FunctionDecl", "indirect invocation")
            name = ref["name"]
            index, scratch, width = functions[name]
            ranges = []
            for ptr, size in scratch:
                start = offset(args[ptr], model, "void *")
                ranges.append((start, start + constant(args[size])))
            yield name, offset(args[index], model), constant(args[width]) if scratch else None, ranges


def expected(bundle, providers, slots):
    layout = json.loads((bundle / "layout_prefill.json").read_text())
    buffers = layout["memory"]["activations"]["buffers"]
    graph = json.loads((bundle / "ir1_prefill.json").read_text())
    functions, wanted = {}, []
    for provider in providers:
        require(Path(provider).name == provider, "invalid provider")
        m = json.loads((Path("version/v8/kernel_maps") / (provider + ".json")).read_text())
        require(m["id"] == provider, "provider mismatch")
        name = m["impl"]["function"]
        require(name not in functions, "ambiguous function")
        port, = [p for p in m["inputs"] if p["dtype"] == "fp32" and p.get("circuit_port")]
        index, = [i for i, p in enumerate(m["call_abi"]["params"])
                  if "input:" + port["name"] in p.get("ports", [])]
        params = m["call_abi"]["params"]
        scratch = []
        for ptr, param in enumerate(params):
            if param["source"].startswith("scratch:"):
                size, = [i for i, p in enumerate(params)
                         if p["source"] == param["source"].replace("scratch:", "scratch_size:")]
                scratch.append((ptr, size))
        width = None
        if scratch:
            width, = [i for i, p in enumerate(params) if p["source"] == "dim:_input_dim"]
            require(port["shape"] == ["M", "K"], "unsupported scratch input geometry")
        functions[name] = index, scratch, width
        ops = [op for op in graph["ops"] if op.get("kernel") == provider]
        require(ops, "missing provider " + provider)
        for op in ops:
            slot = op["graph_slots"]["inputs"][port["circuit_port"]]
            v = op["interface_validation"]
            require(v["status"] == "validated" and v["provider_id"] == provider and
                    v["inputs"][port["name"]] == slot, "inconsistent port join")
            buf, = [b for b in buffers if b["name"] == slots.get(slot, slot)]
            require(buf["dtype"] == port["dtype"], "wrong layout dtype")
            wanted.append((op["op_id"], name, op["layer"], op["op"], buf["abs_offset"]))
    return functions, sorted(wanted)


def audit(bundle, source, providers, slots):
    functions, wanted = expected(bundle, providers, slots)
    rows = json.loads((bundle / "layout_prefill.json").read_text())["config"]["context_length"]
    failures, hazards = [], []
    for entry in ENTRIES:
        calls = list(actual(source, entry, functions))
        require(len(calls) == len(wanted), f"{entry}: expected {len(wanted)} calls, got {len(calls)}")
        for (_, name, layer, op, target), (callee, value, width, ranges) in zip(wanted, calls):
            require(callee == name, f"{entry}: expected {name}, got {callee}")
            if target != value:
                failures.append(dict(entry=entry, layer=layer, op=op, function=name,
                                     expected=target, actual=value))
            for start, end in ranges:
                # Check the required input even if the actual pointer is also wrong.
                # Fixing just the read could otherwise expose a latent write overlap.
                size = 4 * rows * width
                require(size > 0 and end > start, "invalid span")
                if start < target + size and target < end:
                    hazards.append(dict(entry=entry, layer=layer, op=op, function=name,
                                        live_input=[target, target + size], scratch=[start, end],
                                        actual_overlaps=start < value + size and value < end))
    return dict(scratch_hazards=len(hazards), checked=len(wanted)*len(ENTRIES), mismatches=len(failures),
                operations=dict(collections.Counter(f["op"] for f in failures)), failures=failures, hazards=hazards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("providers", nargs="+")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--slot", action="append", default=[], metavar="SEMANTIC=BUFFER")
    args = parser.parse_args()
    report = audit(args.bundle, args.source or args.bundle / "model_v8.c", args.providers,
                   dict(x.split("=", 1) for x in args.slot))
    print(json.dumps(report, indent=2))
    raise SystemExit(int(bool(report["failures"] or report["hazards"])))
