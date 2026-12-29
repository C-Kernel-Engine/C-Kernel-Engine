"""Lower single-token checked stages for the pinned 3.1 Flash decoder."""

import argparse
import json
from math import prod
from pathlib import Path
from version.v8.scripts.checked_circuit_authoring_v8 import Graph
from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph

MAPS = Path(__file__).resolve().parents[1] / "kernel_maps"
D, V, H, W = 4096, 157184, 64, 8192


PACKED = {"iq1_s": 50, "iq2_xxs": 66, "iq3_xxs": 98, "q4_k": 144, "q6_k": 210}


def stored_bytes(shape, dtype):
    if dtype.lower() in PACKED:
        if shape[-1] % 256:
            raise ValueError("unaligned packed projection")
        return prod(shape) // 256 * PACKED[dtype.lower()]
    return prod(shape) * dict(BF16=2, I8=1, F32=4)[dtype]


class Stage:
    def __init__(self, name, packed=None):
        self.packed = packed
        self.name = name
        self.g = Graph("ling_" + name, 1, D, H, 1280)
        self.g.buffers.clear()
        self.types = {}
        self.state = {}
        self.g.circuit["state_transitions"] = self.state

    def emit(self, kernel, inputs, weights, outputs, dims, constants=None, **params):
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

    def projection(self, label, x, key, k, n, bf=False):
        if self.packed and (not bf or self.name == "head"):
            self.emit(
                f"linear_rows_{self.packed}_checked_f32",
                x,
                key + ".weight",
                label,
                dict(M=1, K=k, N=n),
                dict(weight_bytes=stored_bytes([n, k], self.packed)),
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

    def norm(self, label, x, key, k=D, p=None):
        self.emit(
            "rms_prefix_f32_checked",
            x,
            key + ".weight",
            label,
            dict(R=1, P=p or k, K=k),
        )
        return label

    def add(self, label, x, y):
        self.emit("add_rows_checked_f32", x + " " + y, "", label, dict(N=D))

    def attention(self, mla, capacity):
        x = self.norm("normalized", "external:hidden", "input_layernorm")

        def project(p, k, n, z=x, bf=False):
            return self.projection(p, z, "attention." + p, k, n, bf)

        if mla:
            qa = project("q_a_proj", D, 1536)
            q = project(
                "q_b_proj",
                1536,
                12288,
                self.norm("qa", qa, "attention.q_a_layernorm", 1536),
            )
            latent = project("kv_a_proj_with_mqa", D, 576)
            kv = project(
                "kv_b_proj",
                512,
                16384,
                self.norm("kva", latent, "attention.kv_a_layernorm", 512, 576),
            )
            gate = project("g_proj", D, H, bf=True)
            self.emit(
                "mla_interleaved_step_checked",
                f"{q} {latent} {kv} {gate} external:position external:cache",
                "",
                "context next_cache",
                dict(R=1, Q=12288, P=576, V=16384, H=H, C=capacity, S=H * 320, W=W),
            )
            self.state["cache"] = "next_cache"
        else:
            for p in "qkv":
                z = project(p + "_proj", D, W)
                self.emit(
                    "conv4_silu_step_checked",
                    f"{z} external:past_{p}",
                    f"attention.{p}_conv1d.weight",
                    f"conv_{p} next_{p}",
                    dict(R=1, K=W, T=3, F=4),
                )
                self.state["past_" + p] = "next_" + p
            project("f_proj", D, W)
            project("b_proj", D, H, bf=True)
            project("g_proj", D, W)
            self.emit(
                "channel_delta_step_checked",
                "conv_q conv_k conv_v f_proj b_proj g_proj external:cache",
                "attention.dt_bias attention.A_log attention.o_norm.weight",
                "context next_cache",
                dict(R=1, W=W, H=H, D=128),
            )
            self.state["cache"] = "next_cache"
        z = project("dense" if mla else "o_proj", W, D, "context")
        self.add("skip_sum", "external:hidden", z)
        self.norm("post", "skip_sum", "post_attention_layernorm")

    def ffn(self, width, limit, expert):
        self.projection("gate", "external:hidden", "gate_proj", D, width)
        self.projection("up", "external:hidden", "up_proj", D, width)
        self.emit(
            "clamped_swiglu_rows_checked_f32",
            "gate up",
            "",
            "swiglu",
            dict(N=width),
            limit=limit,
        )
        self.projection("down", "swiglu", "down_proj", width, D)
        if expert:
            self.emit(
                "weighted_residual_checked",
                "external:running down external:route",
                "",
                "accum",
                dict(R=1, K=D),
            )

    def compile(self, root):
        folder = root / self.name
        folder.mkdir(parents=True, exist_ok=True)
        graph = self.g.finish().circuit
        path = folder / "circuit.json"
        path.write_text(json.dumps(graph))
        entries = []
        offset = 4096
        for name, (shape, dtype) in self.g.weights.items():
            size = stored_bytes(shape, dtype)
            offset = (offset + 63) & ~63
            entries.append(
                dict(name=name, shape=shape, dtype=dtype, size=size, file_offset=offset)
            )
            offset += size
        config = dict(
            model=graph["name"],
            arch=graph["name"],
            activation_buffer_dtypes=self.types,
            numerical_contract_mode="production",
            num_layers=1,
            embed_dim=D,
            num_heads=H,
            num_kv_heads=H,
            head_dim=128,
            intermediate_size=1280,
            context_length=1,
            max_seq_len=1,
            vocab_size=V,
        )
        source = dict(template=graph, entries=entries, config=config, quant_summary={})
        layout, plan, *_ = compile_native_graph(folder, source, path)
        print(
            self.name,
            len(plan["operations"]),
            layout["memory"]["arena"]["total_size"],
            flush=True,
        )


def stages(capacity, packed=None, mixed=False):
    g = Stage("embedding")
    g.emit(
        "bf16_token_lookup_checked",
        "external:token",
        "model.word_embeddings.weight",
        "hidden",
        dict(R=1, N=V, K=D, S=1),
    )
    yield g
    for name in ("kda", "mla"):
        g = Stage(name, "q4_k" if mixed else None)
        g.attention(name == "mla", capacity)
        yield g
    g = Stage("router")
    g.projection("scores", "external:hidden", "mlp.gate", D, 512, True)
    g.emit(
        "grouped_sigmoid_router_checked_f32",
        "scores",
        "mlp.gate.expert_bias",
        "ids routes",
        dict(R=1, E=512, K=8),
        dict(groups=8, selected_groups=4),
        route_scale=2.5,
    )
    yield g
    for name, width, limit, expert in [
        ("dense", 10240, float.fromhex("0x1.fffffep+127"), False),
        ("shared", 1280, float.fromhex("0x1.fffffep+127"), False),
        ("shared_clamped", 1280, 10.0, False),
        ("expert", 1280, float.fromhex("0x1.fffffep+127"), True),
        ("expert_clamped", 1280, 10.0, True),
    ]:
        g = Stage(name, packed if expert else ("q4_k" if mixed else None))
        g.ffn(width, limit, expert)
        yield g
    g = Stage("skip_sum")
    g.add("hidden", "external:skip", "external:branch")
    yield g
    g = Stage("head", "q6_k" if mixed else None)
    g.norm("normalized", "external:hidden", "model.norm")
    g.projection("scores_out", "normalized", "lm_head", D, V, True)
    g.emit(
        "audio_argmax_last_row_checked_f32",
        "scores_out",
        "",
        "prediction",
        dict(R=1, C=V),
        dict(selected_elements=1, row_stride=V),
    )
    yield g


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--stage", action="append")
    parser.add_argument(
        "--packed",
        choices=[fmt for fmt in PACKED if fmt.startswith("iq")],
        help="routed expert projections only",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Q4_K FP8 attention and non-routed FFN projections, Q6_K vocabulary head",
    )
    args = parser.parse_args()
    if not 1 <= args.capacity <= 32768:
        parser.error("capacity must be between 1 and 32768")
    graphs = list(stages(args.capacity, args.packed, args.mixed))
    if args.stage and set(args.stage) - {g.name for g in graphs}:
        parser.error("unknown stage")
    for stage in graphs:
        if not args.stage or stage.name in args.stage:
            stage.compile(args.root)
