#!/usr/bin/env python3
"""Reconcile one trusted, straight-line checked bundle with its circuit and parsed C."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from build_ir_v8 import load_kernel_registry
from checked_bundle_evidence_v8 import digest_json, load_verified_checked_bundle



def require(condition, message):
    if not condition:
        raise ValueError(message)


def walk(node):
    yield node
    for child in node.get("inner", []):
        yield from walk(child)


def source_expr(source, node):
    span = node["range"]
    begin, end = [span[k].get("expansionLoc", span[k]) for k in ("begin", "end")]
    return source[begin["offset"]:end["offset"] + end["tokLen"]].decode()


def parsed_calls(path, entry, layout):
    """Read real calls from the definition; prototypes and comments have no calls."""
    ast = json.loads(subprocess.check_output([
        "clang", "-std=c11", "-fsyntax-only", "-Xclang", "-ast-dump=json",
        str(path),
    ]))
    bodies = [child for f in ast["inner"] if f["kind"] == "FunctionDecl"
              and f["name"] == entry for child in f.get("inner", [])
              if child["kind"] == "CompoundStmt"]
    require(len(bodies) == 1, "missing or ambiguous generated entry")
    source = path.read_bytes()
    memory = layout["memory"]
    offsets = {b["define"]: b["abs_offset"] for b in
               memory["activations"]["buffers"] + memory["weights"]["entries"]}
    direct = {id(n) for stmt in bodies[0]["inner"]
              if stmt["kind"] == "BinaryOperator" and stmt.get("opcode") == "="
              for n in stmt["inner"][1:] if n["kind"] == "CallExpr"}
    calls = []
    for node in walk(bodies[0]):
        if node["kind"] == "CallExpr":
            require(id(node) in direct, "unsupported nested or conditional provider call")
            callee, *args = node["inner"]
            for arg in args:
                for part in walk(arg):
                    start = part.get("range", {}).get("begin", {})
                    if part["kind"] != "IntegerLiteral" or "expansionLoc" not in start:
                        continue
                    macro = source_expr(source, part)
                    if macro in offsets:
                        require(int(part["value"]) == offsets[macro], f"{macro}: wrong arena offset")
            refs = [n["referencedDecl"] for n in walk(callee) if n["kind"] == "DeclRefExpr"]
            require(len(refs) == 1 and refs[0]["kind"] == "FunctionDecl",
                    "unsupported indirect call in generated entry")
            calls.append((refs[0]["name"], [source_expr(source, a) for a in args]))
    return calls


def declared_ops(graph):
    for block_id in graph["sequence"]:
        block = graph["block_types"][block_id]
        for section in block["sequence"]:
            group = block[section]
            if isinstance(group, dict):
                require(group.get("type") == "dense" and "ops" in group,
                        "unsupported circuit body")
                group = group["ops"]
            yield from group


def check_declared_bindings(graph, contract):
    """Check a reviewed subset of named circuit ports before lowering."""
    require(graph.get("checked_native_entry") is True, "unsupported circuit: expected a checked native entry")
    require(isinstance(contract, dict), "expected a binding contract object")
    require(contract.get("circuit") == graph["name"], f"{graph['name']}: wrong binding contract")
    expected = contract.get("operations")
    require(isinstance(expected, dict) and expected, "binding contract requires named operations")
    by_id = {}
    for op in declared_ops(graph):
        key = op["id"]
        require(key not in by_id, f"{graph['name']}: duplicate operation {key}")
        by_id[key] = op
    positions = {key: index for index, key in enumerate(by_id)}
    for edge in contract.get("precedes", []):
        require(isinstance(edge, list) and len(edge) == 2 and all(isinstance(k, str) for k in edge),
                "expected a pair of operation IDs in precedes")
        producer, consumer = edge
        require(producer in expected and consumer in expected and producer in by_id and consumer in by_id,
                f"{graph['name']}: missing reviewed endpoint for {producer} -> {consumer}")
        require(positions[producer] < positions[consumer],
                f"{graph['name']}: expected {producer} before {consumer}")
    for key, groups in expected.items():
        label = f"{graph['name']}.{key}"
        require(key in by_id, f"{label}: missing operation")
        op = by_id[key]
        available = {**op.get("graph_slots", {}), "weights": op.get("weight_refs", {})}
        require(isinstance(groups, dict) and groups, f"{label}: missing expected bindings")
        for group, ports in groups.items():
            require(group in ("inputs", "outputs", "weights") and isinstance(ports, dict) and ports,
                    f"{label}: invalid binding group {group}")
            for port, wanted in ports.items():
                require(isinstance(wanted, str) and wanted, f"{label}.{group}.{port}: invalid expected binding")
                actual = available.get(group, {}).get(port)
                require(actual == wanted, f"{label}.{group}.{port}: expected {wanted}, found {actual}")


def reconcile(graph, ir, layout, calls, providers):
    entry = graph["native_entry"]
    require(not entry.get("segments") and entry == ir["entry"], "unsupported entry contract")
    require(layout["memory"] == ir["memory"], "IR and layout disagree")
    ops = list(declared_ops(graph))
    require(ops and len(ops) == len(ir["operations"]) == len(calls),
            "unequal declared, lowered and emitted call counts")
    require(len({op["id"] for op in ops}) == len(ops), "unsupported repeated operation ID")
    receipt = []
    for expected, op, (callee, operands) in zip(ops, ir["operations"], calls):
        require(not op.get("fused_from"), "fused call needs explicit source operation coverage")
        key = expected["id"]
        provider_id = op["call_abi"]["kernel_id"]
        require((key, expected["op"], expected["kernel"]) ==
                (op["template_op_id"], op["op"], provider_id), f"{key}: lowering mismatch")
        provider = providers[provider_id]
        require(provider["impl"]["function"] == callee == op["function"],
                f"{key}: selected provider and emitted callee disagree")
        args = op["args"]
        params = provider["call_abi"]["params"]
        require([(a["name"], a["source"]) for a in args] ==
                [(p["name"], p["source"]) for p in params], f"{key}: map ABI mismatch")
        require(operands == [a["expr"] for a in args], f"{key}: emitted operand mismatch")
        slots = expected["graph_slots"]
        refs = {**slots["inputs"], **slots["outputs"]}
        for arg in args:
            port = arg["source"].partition(":")[2]
            if "buffer_ref" in arg and port in refs:
                require(arg["buffer_ref"] == refs[port].removeprefix("external:"),
                        f"{key}: circuit buffer mismatch for {port}")
            if "weight_ref" in arg:
                require(expected["weight_refs"][port] == arg["weight_ref"],
                        f"{key}: circuit weight mismatch for {port}")
        receipt.append(dict(operation=key, provider=provider_id, function=callee))
    return receipt


def audit(folder, pinned_digest):
    path = folder / "build-identity.json"
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pinned_digest, "identity file mismatch")
    identity = json.loads(raw)
    inputs = identity["identity_inputs"]
    paths = {"circuit": "circuit.json", "call_ir": "call.json", "layout": "layout.json",
             "generated_source": "generated.c"}
    for key, filename in paths.items():
        require(hashlib.sha256((folder / filename).read_bytes()).hexdigest() ==
                inputs[key + "_sha256"], f"{filename}: build input mismatch")
    graph, ir, layout = [json.loads((folder / p).read_bytes()) for p in
                         ("circuit.json", "call.json", "layout.json")]
    providers = {p["id"]: p for p in load_kernel_registry()["kernels"]}
    selected = inputs["selected_provider_sha256"]
    require(set(selected) == {op["call_abi"]["kernel_id"] for op in ir["operations"]},
            "provider inventory disagrees with lowered calls")
    for provider_id, digest in selected.items():
        require(digest_json(providers[provider_id]) == digest,
                f"{provider_id}: provider revision mismatch")
    calls = parsed_calls(folder / "generated.c", graph["native_entry"]["function"], layout)
    receipt = reconcile(graph, ir, layout, calls, providers)
    load_verified_checked_bundle(folder / "generated.so", path, pinned_digest)
    return dict(scope="checked_entry", circuit=graph["name"], calls=receipt,
                library_sha256=identity["library_sha256"], loaded_identity="verified",
                end_to_end="not_tested")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--identity-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.bundle, args.identity_sha256), indent=2))
