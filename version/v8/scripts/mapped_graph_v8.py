"""Lower declarative mapped stages through the existing checked graph compiler."""

import json
from math import prod
from pathlib import Path
from version.v8.scripts.checked_circuit_authoring_v8 import Graph

MAPS = Path(__file__).resolve().parents[1] / "kernel_maps"


PACKED = {"iq1_s": 50, "iq2_xxs": 66, "iq3_xxs": 98, "q4_k": 144, "q6_k": 210}


def stored_bytes(shape, dtype):
    if dtype.lower() in PACKED:
        if shape[-1] % 256:
            raise ValueError("unaligned packed projection")
        return prod(shape) // 256 * PACKED[dtype.lower()]
    return prod(shape) * dict(BF16=2, I8=1, F32=4)[dtype]


class Stage:
    def __init__(self, spec, name):
        geom = self.geom = spec["geometry"]
        self.name = name
        self.g = Graph(
            spec["name"] + "_" + name, 1, geom["width"], geom["heads"], geom["inner"]
        )
        self.g.buffers.clear()
        self.types = {}
        self.state = {}
        self.g.circuit["state_transitions"] = self.state

    def emit(self, kernel, inputs, weights, outputs, dims, constants=None, **params):
        if not kernel.isidentifier():
            raise ValueError("invalid kernel id")
        spec = json.loads((MAPS / (kernel + ".json")).read_text())
        if spec.get("numerical_capabilities"):
            (cap,) = spec["numerical_capabilities"]
            op = spec["op"]
            rule = dict(
                op=op,
                operation_interface=spec["operation_interface"],
                template_ops=[op],
                phases=dict(
                    prefill=dict(
                        contract_id=cap["contract_id"],
                        validation="validated",
                        evidence=spec["tests"]["unit"][0],
                    )
                ),
                checkpoint=dict(
                    id="decoder." + op,
                    producer=op,
                    logical_layout="token_major",
                    axis_names=["token", "channel"],
                ),
            )
            self.g.circuit.setdefault("required_numerical_contracts", {})[op] = rule
        slots = dict(inputs={}, outputs={})
        scalars = {
            key: dims[dim]
            for dim, key in spec["call_constant_contract"]["shape_symbols"].items()
        }
        node = dict(
            id=outputs.split()[0],
            op=spec["op"],
            kernel=kernel,
            returns_status=True,
            params=dict(**dims, **params, call_constants=scalars),
            graph_slots=slots,
        )
        for group, refs in (
            ("inputs", inputs),
            ("weights", weights),
            ("outputs", outputs),
        ):
            for port, ref in zip(spec.get(group, []), refs.split(), strict=True):
                key, dtype = port["name"], port["dtype"]
                shape = [dims[d] if isinstance(d, str) else d for d in port["shape"]]
                scalars[key + "_elements"] = prod(shape)
                if group == "weights":
                    node.setdefault("weight_refs", {})[key] = ref
                    self.g.weights[ref] = (
                        shape,
                        dtype.upper()
                        if dtype in PACKED
                        else dict(fp32="F32", bf16="BF16", i8="I8")[dtype],
                    )
                    continue
                name = ref.removeprefix("external:")
                if name in self.g.buffers:
                    if (
                        group == "outputs"
                        or self.types[name] != dtype
                        or prod(self.g.buffers[name]["shape"]) != prod(shape)
                    ):
                        raise ValueError((kernel, name, shape))
                    if self.g.buffers[name]["shape"] != shape:
                        node.setdefault("contiguous_views", {})[key] = shape
                else:
                    if group == "inputs" and not ref.startswith("external:"):
                        raise ValueError(ref)
                    self.g.buffers[name] = dict(shape=shape)
                    self.types[name] = dtype
                slots[group][key] = ref
        scalars.update(constants or {})
        required = {
            p["source"][8:]
            for p in spec["call_abi"]["params"]
            if p["source"].startswith("runtime:")
        }
        for k in set(scalars) - required:
            del scalars[k]
        if required != scalars.keys():
            raise ValueError((kernel, required - scalars.keys()))
        self.g.ops.append(node)

    def projection(self, label, x, key, k, n, bf, packed):
        if packed:
            self.emit(
                f"linear_rows_{packed}_checked_f32",
                x,
                key + ".weight",
                label,
                dict(M=1, K=k, N=n),
                dict(weight_bytes=stored_bytes([n, k], packed)),
            )
        elif bf:
            self.emit(
                "bf16_logits_checked", x, key + ".weight", label, dict(R=1, K=k, N=n)
            )
        else:
            self.emit(
                "block_e4m3_matvec_checked",
                x,
                key + ".weight " + key + ".weight_scale_inv",
                label,
                dict(R=1, K=k, N=n, U=(n + 127) // 128, V=k // 128),
            )
        return label


def stages(spec, capacity, packed=None, mixed=False, factory=Stage):
    if spec["schema"] != "cke.mapped_request.v1":
        raise ValueError("invalid request schema")
    routed = set()
    for item in spec["request"]["body"]:
        if "reduce" in item:
            stage = item["stage"]
            routed.update(
                [stage]
                if isinstance(stage, str)
                else [stage["normal"], stage["clamped"]]
            )
    for name, stage in spec["stages"].items():
        if not name.isidentifier():
            raise ValueError(name)
        g = factory(spec, name)
        for op in stage["ops"]:
            if "projection" in op:
                if op["storage"] not in ("bf16", "e4m3"):
                    raise ValueError(op)
                fmt = packed if name in routed else op["mixed"] if mixed else None
                g.projection(
                    op["outputs"],
                    op["inputs"],
                    op["projection"],
                    op["width"],
                    op["channels"],
                    op["storage"] == "bf16",
                    fmt,
                )
            else:
                dims = {
                    key: capacity if val == "$capacity" else val
                    for key, val in op["dims"].items()
                }
                g.emit(
                    op["kernel"],
                    op["inputs"],
                    op["weights"],
                    op["outputs"],
                    dims,
                    op["constants"],
                    **op["params"],
                )
        g.state.update(stage["states"])
        yield g
