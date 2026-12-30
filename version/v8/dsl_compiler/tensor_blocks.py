"""Expand bounded, named tensor blocks into checked IR input.

Each instruction declares result name, provider, shape, sources in registered
port order (activations then weights) and remaining scalar dimensions.
No model or checkpoint names participate in lowering.
"""

import json
import math
import re
from pathlib import Path

from version.v8.scripts.checked_circuit_authoring_v8 import Graph

ROOT = Path(__file__).resolve().parents[1]


def expand(doc):
    if doc["tensor_blocks_version"] != 1:
        raise ValueError("unsupported tensor block version")
    budget = 4096
    name = doc["name"]
    if not re.fullmatch("[a-z][a-z0-9_]*", name):
        raise ValueError("invalid circuit name")
    graph = Graph(name, 1, 1, 1, 1)
    graph.buffers.clear()
    registry = json.loads((ROOT / "kernel_maps/KERNEL_REGISTRY.json").read_text())
    providers = {m["id"]: m for m in registry["kernels"]}
    params = {}
    storage = doc["tensor_storage"]
    names = {}
    inputs = set(doc["inputs"])

    def size(value):
        if type(value) is not int or not 0 < value <= 2**27:
            raise ValueError(f"invalid element count {value}")
        return value

    for key, count in doc["inputs"].items():
        graph.buffers[key] = {"shape": [size(count)]}
    if "prefix" in doc:
        prefix = doc["prefix"]
        if not re.fullmatch("[a-z][a-z0-9_]*", prefix):
            raise ValueError("invalid prefix")
        base = json.loads((ROOT / "circuits" / f"{prefix}.json").read_text())
        if base["sequence"] != list(base["block_types"]) or len(base["sequence"]) != 1:
            raise ValueError("expected one bounded prefix block")
        for key in inputs:
            if graph.buffers[key] != base["activation_buffers"][key]:
                raise ValueError("prefix input mismatch")
        graph.buffers.update(base["activation_buffers"])
        block = base["block_types"][base["sequence"][0]]
        if block["header"] or block["footer"]:
            raise ValueError("expected a dense prefix")
        graph.ops.extend(block["body"]["ops"])
        graph.circuit["required_numerical_contracts"] = base[
            "required_numerical_contracts"
        ]

    graph.circuit.setdefault("required_numerical_contracts", {}).update(
        doc.get("required_numerical_contracts", {})
    )

    def emit(inst):
        slot, provider, shape, sources, attrs = inst
        if slot in graph.buffers or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", slot):
            raise ValueError(f"invalid or duplicate result {slot}")
        m = providers[provider]
        if not m["op"].startswith("tensor_") or [o["name"] for o in m["outputs"]] != [
            "output"
        ]:
            raise ValueError("requires flat single-output tensor provider")
        count = size(math.prod(size(n) for n in shape))
        dims = {"output_n": count}
        refs = {}
        ports = {}
        for p, key in zip(m["inputs"] + m["weights"], sources, strict=True):
            role = p["name"]
            if p["storage_class"] == "weight":
                dtype, count_w = storage[key]
                if dtype != p["dtype"]:

                    raise ValueError(f"invalid storage for {key}")
                ident = names.setdefault(key, f"w{len(names)}")

                params[ident] = (
                    [size(count_w)],
                    {"fp32": "F32", "i8": "I8"}[p["dtype"]],
                )
                refs[role] = ident
                n = count_w
            else:
                n = math.prod(graph.buffers[key]["shape"])
                ports[role] = ("external:" if key in inputs else "") + key
            dims[role + "_n"] = size(n)
        remaining = [d for d in m["dims"] if d not in dims]
        for key, value in zip(remaining, attrs, strict=True):
            if type(value) is not int or not 0 <= value <= 2**30:
                raise ValueError(f"invalid {key}")
            dims[key] = value
        if set(m["dims"]) != set(dims):
            raise ValueError("map dimension mismatch")
        dims.update({k.upper(): v for k, v in dims.items() if k.endswith("_n")})
        graph.op(slot, m["op"], provider, ports, count, {}, refs=refs)
        graph.ops[-1]["params"] = dims
        graph.buffers[slot]["shape"] = [count]

    def resolve(x, env):
        if isinstance(x, dict) and set(x) == {"scale", "divisor", "value"}:
            return resolve(x["value"], env) // size(x["divisor"]) * size(x["scale"])
        if isinstance(x, str):
            if x.startswith("$"):
                return env[x[1:]]
            return re.sub(r"\{(\w+)\}", lambda m: str(env[m[1]]), x)
        if isinstance(x, list):
            return [resolve(y, env) for y in x]
        return x

    def visit(block, env, path):
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise ValueError("too many block invocations")
        if block in path or len(path) >= 16:
            raise ValueError("recursive or excessive block expansion")
        for item in doc["block_types"][block]["instructions"]:
            if len(graph.ops) >= 4096:
                raise ValueError("too many operations")
            if isinstance(item, list):
                emit(resolve(item, env))
            else:
                args = {k: resolve(v, env) for k, v in item["bind"].items()}
                child = env | args
                if "repeat" not in item:
                    visit(item["use"], child, path + (block,))
                else:
                    start, update = item["carry"]
                    current = resolve(start, child)
                    for index in range(size(item["repeat"])):
                        iteration = child | {"i": index, "carry": current}
                        visit(item["use"], iteration, path + (block,))
                        current = resolve(update, iteration)

    visit(doc["entry"], {}, ())
    if not doc["outputs"] or set(doc["outputs"]) - graph.buffers.keys():
        raise ValueError("missing declared output")
    if set(storage) != set(names):
        raise ValueError("unused storage declarations")
    return graph.finish().circuit, names, params
