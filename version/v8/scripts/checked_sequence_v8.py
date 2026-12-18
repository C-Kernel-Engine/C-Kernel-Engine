"""Expand named sections into a checked graph, with explicit state transactions."""

from pathlib import Path
from math import prod
import json
from version.v8.scripts.checked_circuit_authoring_v8 import Graph

V8 = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


class Sequence:
    def __init__(self, name, template, contracts):
        self.template = template
        self.d = template["dimensions"]
        self.graph = Graph(name, 1, self.d["width"], 1, self.d["dense_width"])
        self.graph.buffers.clear()
        self.values = {}
        self.states = {}
        self.contracts = contracts
        self.rules = {}
        self.maps = {}
        self.names = {}

    def section(self, section, prefix=""):
        g = self.graph
        for outputs, key, inputs, weights, dims, *params in self.template["sections"][section]:
            op = key + "_checked"
            rule = self.contracts[op]
            self.rules[op] = rule
            if op not in self.maps:
                registry = read(V8 / "kernel_maps/KERNEL_REGISTRY.json") if not self.maps else self.registry
                self.registry = registry
                candidates = [
                    m
                    for m in registry["kernels"]
                    if m["op"] == op and m.get("operation_interface") == rule["operation_interface"]
                ]
                if len(candidates) != 1:
                    raise ValueError(f"expected one ABI for {op}")
                self.maps[op] = candidates[0]
            spec = self.maps[op]
            v = {k: self.d[x] for k, x in dims.items()}
            constants = {n: v[k] for k, n in spec["call_constant_contract"]["shape_symbols"].items()}
            label = f"step{len(g.ops)}_{key}"
            node = {
                "id": label,
                "op": op,
                "returns_status": True,
                "graph_slots": {"inputs": {}, "outputs": {}},
                "params": {**v, **(params[0] if params else {}), "call_constants": constants},
            }
            slot = node["graph_slots"]
            for group, refs in [("inputs", inputs), ("weights", weights), ("outputs", outputs)]:
                for port, ref in zip(spec[group], refs.split(), strict=True):
                    n = port["name"]
                    shape = [v[q] for q in port["shape"]]
                    dtype = port["dtype"]
                    constants[n + "_elements"] = prod(shape)
                    if group == "weights":
                        source = ref[1:] if ref.startswith("/") else prefix + ref
                        name = source.replace("*", "bank")
                        desc = (shape, {"fp32": "F32", "i8": "I8", "bf16": "BF16"}[dtype])
                        if g.weights.setdefault(name, desc) != desc:
                            raise ValueError(source)
                        self.names[name] = source
                        node.setdefault("weight_refs", {})[n] = name
                    elif group == "inputs":
                        if ref.startswith("@"):
                            name = prefix.replace(".", "_") + ref[1:]
                            self.values[ref] = name
                        elif ref in self.values:
                            name = self.values[ref]
                        elif ref in ("token", "previous", "position"):
                            name = ref
                        else:
                            raise ValueError(f"missing producer for {ref}")
                        if name not in g.buffers:
                            g.buffers[name] = {"shape": shape, "dtype": dtype}
                            slot[group][n] = "external:" + name
                        else:
                            desc = g.buffers[name]
                            if desc["dtype"] != dtype:
                                raise ValueError((label, n, desc))
                            if desc["shape"] != shape:
                                if n not in self.template.get("views", {}).get(section, {}).get(
                                    key, []
                                ) or prod(desc["shape"]) != prod(shape):
                                    raise ValueError((label, n, desc, shape))
                                node.setdefault("contiguous_views", {})[n] = shape
                            slot[group][n] = (
                                "external:" if ref in ("token", "previous", "position") else ""
                            ) + name
                    else:
                        name = label + "_" + ref.lstrip("+")
                        if ref.startswith("+"):
                            old = self.values["@" + ref[1:]]
                            if g.buffers[old]["shape"] != shape or old in self.states:
                                raise ValueError(old)
                            self.states[old] = name
                        self.values[ref] = name
                        slot[group][n] = name
                        g.buffers[name] = {"shape": shape, "dtype": dtype}
            g.ops.append(node)
        return self

    def finish(self):
        g = self.graph.finish()
        if not hasattr(self, "dtypes"):
            self.dtypes = {name: desc.pop("dtype") for name, desc in g.buffers.items()}
        g.circuit["required_numerical_contracts"] = self.rules
        g.circuit["state_transitions"] = self.states
        return g.circuit, g.weights


def compile_sequence(folder, seq):
    from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph

    folder.mkdir(parents=True, exist_ok=True)
    graph, weights = seq.finish()
    entries = []
    offset = 4096
    for name, (shape, dtype) in weights.items():
        size = prod(shape) * {"BF16": 2, "F32": 4, "I8": 1}[dtype]
        offset = (offset + 63) & ~63
        entries.append(dict(name=name, shape=shape, dtype=dtype, size=size, file_offset=offset))
        offset += size
    width = seq.d["width"]
    config = dict(
        activation_buffer_dtypes=seq.dtypes,
        model=graph["name"],
        arch=graph["name"],
        num_layers=1,
        embed_dim=width,
        num_heads=1,
        num_kv_heads=1,
        head_dim=width,
        intermediate_size=seq.d["dense_width"],
        context_length=1,
        max_seq_len=1,
        vocab_size=1,
        numerical_contract_mode="production",
    )
    path = folder / "circuit.json"
    path.write_text(json.dumps(graph))
    return compile_native_graph(
        folder, dict(template=graph, entries=entries, config=config, quant_summary={}), path, emit_object=True
    )
