"""Bind a dense FP32 image circuit to concrete v8 providers before normal checked lowering."""

import json
from math import prod
from pathlib import Path
import re

from version.v8.scripts.checked_circuit_authoring_v8 import Graph, execution_port

V8 = Path(__file__).resolve().parents[1]
CIRCUITS = V8 / "circuits" / "vision"


def _extent(term, params):
    """Map dimensions here contain only symbols, products and exact integer ratios."""
    if type(term) is int and term > 0:
        return term
    if not isinstance(term, str) or not re.fullmatch(r"[A-Z]+(?:\*[A-Z]+)*(?:/[1-9][0-9]*)?", term):
        raise ValueError(f"unsupported map dimension {term!r}")
    numerator, _, divisor = term.partition("/")
    values = [params.get(key) for key in numerator.split("*")]
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError(f"invalid dimension for {term}")
    size, remainder = divmod(prod(values), int(divisor or 1))
    if remainder:
        raise ValueError(f"inexact map dimension {term}")
    return size


def _constants(provider, params, shapes, literals):
    """Derive tight spans and row strides from the selected kernel map."""
    contract = provider["call_constant_contract"]
    constants = dict(literals)

    def bind(key, value):
        if constants.setdefault(key, value) != value:
            raise ValueError(f"conflicting ABI constant {key}")

    for symbol, key in contract.get("shape_symbols", {}).items():
        bind(key, params[symbol])
    for span in contract["buffer_spans"]:
        key = span["elements"]
        shape = shapes[span["pointer"]]
        bind(key, prod(shape))
        if "stride" in span:
            bind(span["stride"], shape[-1])
    runtime = {arg["source"].split(":", 1)[1] for arg in provider["call_abi"]["params"]
               if arg["source"].startswith("runtime:")}
    if constants.keys() != runtime:
        raise ValueError(f"call constant mismatch for {provider['id']}")
    return constants


def _provider(kernel, maps):
    if not isinstance(kernel, str) or not kernel.isidentifier():
        raise ValueError("invalid kernel ID")
    if kernel not in maps:
        path = V8 / "kernel_maps" / (kernel + ".json")
        if not path.is_file():
            raise ValueError(f"unknown provider {kernel}")
        provider = json.loads(path.read_text())
        if provider["id"] != kernel:
            raise ValueError(f"provider ID mismatch for {kernel}")
        maps[kernel] = provider
    return maps[kernel]


def _emit(graph, node, dims, maps, state, layer):
    def resolve(value):
        if not isinstance(value, str):
            return value
        if value not in dims:
            raise ValueError(f"unknown dimension {value}")
        return dims[value]

    def label(value):
        if value == "$state" and state is not None:
            return state
        if layer is not None:
            value = value.replace("{i}", str(layer))
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.]*|external:input", value):
            raise ValueError(f"invalid binding {value}")
        return value

    allowed = {"id", "op", "kernel", "inputs", "outputs", "params", "weights",
               "constants", "view", "aligned"}
    if not {"id", "kernel", "inputs", "params"} <= node.keys() or node.keys() - allowed:
        raise ValueError("invalid fields in checked operation")
    name = label(node["id"])
    params = {key: resolve(value) for key, value in node["params"].items()}
    kernel = node["kernel"]
    if "aligned" in node:
        choice = node["aligned"]
        if (set(choice) != {"symbol", "multiple", "kernel"} or choice["symbol"] not in params
                or type(choice["multiple"]) is not int or choice["multiple"] <= 0):
            raise ValueError(f"{name}: invalid alignment selection")
        if params[choice["symbol"]] % choice["multiple"] == 0:
            kernel = choice["kernel"]
    provider = _provider(kernel, maps)
    inputs = {key: label(src) for key, src in node["inputs"].items()}
    outputs = {key: label(dst) for key, dst in node.get("outputs", {"output": name}).items()}
    weights = {key: label(src) for key, src in node.get("weights", {}).items()}
    shapes = {}
    for group, ports in (("inputs", inputs), ("outputs", outputs), ("weights", weights)):
        if ports.keys() != {port["name"] for port in provider[group]}:
            raise ValueError(f"{name}: {group} disagree with {kernel}")
        for port in provider[group]:
            shapes[port["name"]] = [_extent(d, params) for d in port["shape"]]
    for port, src in inputs.items():
        key = "input" if src == "external:input" else src
        actual = graph.buffers.get(key, {}).get("shape", [])
        expected = shapes[port]
        # Flat map ports explicitly consume a contiguous view of the whole buffer.
        matches = actual == expected if len(expected) > 1 else prod(actual) == prod(expected)
        if not actual or not matches:
            raise ValueError(f"{name}: missing or incompatible input {src}")
    for port, key in weights.items():
        if key in graph.weights and graph.weights[key][0] != shapes[port]:
            raise ValueError(f"{name}: inconsistent weight layout for {key}")
        graph.weight(key, *shapes[port])
    for port, dst in outputs.items():
        shape = shapes[port]
        if "view" in node:
            view = [resolve(d) for d in node["view"]]
            if len(outputs) != 1 or any(type(d) is not int or d < 1 for d in view) or prod(view) != prod(shape):
                raise ValueError(f"{name}: invalid output view")
            shape = view
        if dst in graph.buffers:
            raise ValueError(f"duplicate output {dst}")
        graph.buffers[dst] = {"shape": shape}
    spans = {span["pointer"] for span in provider["call_constant_contract"]["buffer_spans"]}
    for port in provider.get("scratch", []):
        if port["name"] in spans:
            shapes[port["name"]] = [_extent(d, params) for d in port["shape"]]
    literals = {key: resolve(value) for key, value in node.get("constants", {}).items()}
    params["call_constants"] = _constants(provider, params, shapes, literals)
    op = {"id": name, "op": node.get("op", provider["op"]), "kernel": kernel,
          "returns_status": True, "graph_slots": {"inputs": inputs, "outputs": outputs}, "params": params}
    if weights:
        op["weight_refs"] = weights
    graph.ops.append(op)


def image_graph(name, *, height, width, patch, merge, channels, heads, inner, layers,
                output_width, tokens, **geometry):
    """Expand the declared header, repeated body and footer into the checked Graph ABI."""
    if not name.isidentifier():
        raise ValueError("invalid image circuit name")
    spec = json.loads((CIRCUITS / (name + ".json")).read_text())
    local = spec.pop("required_numerical_contracts", {})
    fields = {"schema", "name", "header", "body", "footer", "initial", "carry"}
    if set(spec) != fields or not all(spec[key] for key in ("header", "body", "footer")):
        raise ValueError("invalid image circuit sections")
    if spec["schema"] != "cke.checked.vision.v1" or spec["name"] != name:
        raise ValueError("invalid image circuit identity")
    grid_h, grid_w = height // patch, width // patch
    rows, cols = grid_h // merge, grid_w // merge
    dims = dict(height=height, width=width, pixels=height * width, patch=patch, patch_width=3 * patch**2,
                grid_h=grid_h, grid_w=grid_w, patches=grid_h * grid_w, merge=merge,
                groups=rows * cols, group_width=channels * merge**2, rows=rows,
                channels=channels, heads=heads, head_dim=channels // heads, inner=inner,
                tokens=tokens, features=tokens * channels, hidden_elements=tokens * inner,
                output_width=output_width, projection_elements=geometry["projected_rows"] * output_width,
                **geometry)
    # Resolve shared operations once per declaration, before expanding repeated
    # layers. Shape and ABI binding still use the selected provider's map.
    for section in ("header", "body", "footer"):
        for node in spec[section]:
            if "kernel" in node and node.get("op") in local:
                raise ValueError("a numerical operation cannot override its kernel ID")
    unresolved = [node for section in ("header", "body", "footer")
                  for node in spec[section] if "kernel" not in node]
    if not isinstance(local, dict) or set(local) - {node.get("op") for node in unresolved}:
        raise ValueError("unused or invalid image numerical contracts")
    if unresolved:
        from version.v8.scripts import resolve_numerical_execution_contracts_v8 as resolver
        shared = resolver.load_json(V8 / "circuits/shared/numerical_operations.json")
        if local.keys() & shared.keys():
            raise ValueError("image contracts cannot override shared numerical operations")
        shared = {**shared, **local}
        contracts = resolver.load_json(resolver.DEFAULT_CONTRACTS)
        providers = resolver.load_kernel_capabilities(contracts=contracts)
        selected = {}
        for node in unresolved:
            op = node.get("op")
            if op not in shared or "aligned" in node:
                raise ValueError("expected a shared numerical operation without dispatch overrides")
            if op not in selected:
                plan = resolver.resolve_contract(
                    {"name": name, "required_numerical_contracts": {op: shared[op]}},
                    contracts, providers, operation=op, phase="prefill", mode="production")
                selected[op] = plan["kernel"]["id"]
            node["kernel"] = selected[op]
    graph = Graph(name, tokens, channels, heads, inner)
    if local:
        graph.circuit["required_numerical_contracts"] = local
    graph.buffers["input"]["shape"] = [height * width, 3]
    maps = {}
    for node in spec["header"]:
        _emit(graph, node, dims, maps, None, None)
    state = spec["initial"]
    if state not in graph.buffers:
        raise ValueError("missing initial activation")
    for layer in range(layers):
        start = len(graph.ops)
        for node in spec["body"]:
            _emit(graph, node, dims, maps, state, layer)
        state = spec["carry"].replace("{i}", str(layer))
        produced = {dst for op in graph.ops[start:] for dst in op["graph_slots"]["outputs"].values()}
        if state not in produced or graph.buffers[state]["shape"] != [tokens, channels]:
            raise ValueError("layer must produce a shape-preserving carry")
    for node in spec["footer"]:
        _emit(graph, node, dims, maps, state, None)
    if graph.buffers.get("output", {}).get("shape") != [geometry["output_rows"], output_width]:
        raise ValueError("invalid image export shape")
    if len({op["id"] for op in graph.ops}) != len(graph.ops):
        raise ValueError("duplicate image operation ID")
    graph.circuit["execution_exports"] = {
        "schema": "cke.checked.execution_exports.v1",
        "ports": {key: execution_port(graph.circuit, key) for key in ("input", "output")},
        "properties": {"height": height, "width": width, "format": "rgb8"},
        "entries": {"encode": graph.circuit["native_entry"]["function"]},
    }
    return graph.finish()
