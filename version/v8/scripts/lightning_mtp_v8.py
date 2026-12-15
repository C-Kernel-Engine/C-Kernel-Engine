"""Checked Nemotron-H target, pair verification and one-step MTP circuits."""

import math

from version.v8.scripts.checked_bf16_qkv_authoring_v8 import (
    bf16_conversion,
    bf16_weight_lookup,
)
from version.v8.scripts.checked_circuit_authoring_v8 import Graph, sigmoid_router_graph


def build_mtp(c, rows, *, capacity=None, packed=True):
    return _build(c, rows, capacity, packed, target=False)


def build_target(c, capacity, *, verify=False):
    """Generate a one-token or two-token verification entry with independent state for every backbone layer."""
    return _build(c, 2 if verify else 1, capacity, True, target=True)


def _build(c, rows, capacity, packed, target):
    """Share attention, MoE and projection contracts across the generated entries."""
    required = {
        "model_type": "nemotron_h",
        "mtp_layers_block_type": ["attention", "moe"],
        "num_nextn_predict_layers": 1,
        "n_shared_experts": 1,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "mlp_hidden_act": "relu2",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": False,
        "moe_latent_size": None,
        "sliding_window": None,
    }
    for key, value in required.items():
        if type(c.get(key)) is not type(value) or c.get(key) != value:
            raise ValueError(f"unsupported Lightning MTP {key}")
    h, heads, kv, d, v, e, k, i, s = (
        c[key]
        for key in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "n_routed_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "moe_shared_expert_intermediate_size",
        )
    )
    if (
        any(type(n) is not int or n < 1 for n in (rows, h, heads, kv, d, v, e, k, i, s))
        or rows > 128
        or heads % kv
        or k > e
        or e > 1024
        or max(h, i) > 8192
        or heads * d > 32768
        or s > 65536
        or v > 2**31 - 1
    ):
        raise ValueError("invalid Lightning MTP geometry")
    eps, scale = c["layer_norm_epsilon"], c["routed_scaling_factor"]
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in (eps, scale)):
        raise ValueError("invalid Lightning normalization or route scale")
    if capacity is not None and (
        type(capacity) is not int
        or not 1 <= capacity <= c.get("max_position_embeddings", 262144)
        or rows > capacity
        or (rows != 1 and not target)
    ):
        raise ValueError("invalid decode cache capacity")
    if target and capacity is None:
        raise ValueError("target requires a cache")
    a = "mtp.layers.0."

    g = Graph("lightning_target" if target else "lightning_mtp", rows, h, heads, i)
    del g.buffers["input"]
    g.buffers.update(
        draft_ids={"shape": [rows]},
        embedded={"shape": [rows, h]},
        embedding={"shape": [rows, h]},
    )
    if capacity is not None:
        g.circuit["native_entry"]["params"].append({"c_type": "size_t", "name": "position"})
    else:
        g.buffers["ranges"] = {"shape": [rows, 4]}
    if not target:
        g.buffers["hidden"] = {"shape": [rows, h]}
    table = "backbone.embeddings.weight"
    g.weights[table] = ([v, h], "BF16")
    g.ops.append(bf16_weight_lookup("embedded", "external:draft_ids", "embedded", v, rows, h, table))
    g.ops.append(bf16_conversion("embedding", "embedded", "embedding", rows * h, "fp32"))

    def norm(name, source, weight):
        g.op(
            name,
            "rmsnorm_rows_checked",
            "rmsnorm_rows_checked_f32",
            {"input": source},
            h,
            {
                "rows": rows,
                "width": h,
                "input_elements": rows * h,
                "input_stride": h,
                "gamma_elements": h,
                "output_elements": rows * h,
                "output_stride": h,
            },
            refs={"gamma": g.weight(weight, h)},
            R=rows,
            C=h,
            eps=eps,
        )

    def project(name, source, weight, width, channels):
        if not packed:
            from version.v8.scripts.checked_circuit_authoring_v8 import linear

            g.weight(weight, channels, width)
            node = linear(name, source, name, width, channels, rows, weight.removesuffix(".weight"))
            node.update(op="linear_rows_checked_no_bias", kernel="linear_rows_checked_no_bias_f32")
            del node["weight_refs"]["bias"]
            del node["params"]["call_constants"]["linear_bias_elements"]
            g.buffers[name] = {"shape": [rows, channels]}
            g.ops.append(node)
            return
        g.weights[weight] = ([channels, width], "BF16")
        g.op(
            name,
            "linear_rows_checked_no_bias",
            "linear_rows_bf16_lanes_checked_f32",
            {"input": source},
            channels,
            {
                "rows": rows,
                "width": width,
                "channels": channels,
                "input_elements": rows * width,
                "weight_bytes": 2 * channels * width,
                "output_elements": rows * channels,
                "work_elements": rows * channels,
            },
            refs={"weight": weight},
            M=rows,
            K=width,
            N=channels,
            W=rows * channels,
            weight_storage={"weight": "BF16"},
        )

    def attention(a, source):
        norm("attn_norm", source, a + "norm.weight")
        for key, count in (("q", heads), ("k", kv), ("v", kv)):
            project(key, "attn_norm", a + "mixer." + key + "_proj.weight", h, count * d)
        # Nemotron-H attention uses unrotated grouped queries.
        qn, kn = rows * heads * d, rows * kv * d
        if capacity is not None:
            _append_attention(g, heads, kv, d, capacity, rows)
        else:
            g.op(
                "context",
                "attention_ranges_checked",
                "attention_ranges_checked_f32",
                {"query": "q", "key": "k", "value": "v", "ranges": "external:ranges"},
                heads * d,
                {
                    "query_elements": qn,
                    "key_elements": kn,
                    "value_elements": kn,
                    "output_elements": qn,
                    "scratch_elements": qn + rows,
                    "range_elements": rows * 4,
                    "query_tokens": rows,
                    "memory_tokens": rows,
                    "heads": heads,
                    "kv_heads": kv,
                    "head_dim": d,
                },
                Q=rows,
                S=rows,
                H=heads,
                G=kv,
                D=d,
                X=qn + rows,
                scale=d**-0.5,
            )
        project("attention", "context", a + "mixer.o_proj.weight", heads * d, h)
        g.add("attn_residual", source, "attention", h)

    def moe(m, source):
        norm("moe_norm", source, m + "norm.weight")
        router, _, weights = sigmoid_router_graph(
            "gate", rows, h, e, k, scale, m + "mixer.gate.weight", m + "mixer.gate.e_score_correction_bias"
        )
        g.weights.update(weights)
        g.buffers.update(
            {key: spec for key, spec in router["activation_buffers"].items() if key != "hidden"}
        )
        routing = router["block_types"]["block"]["body"]["ops"]
        routing[0]["graph_slots"]["inputs"]["input"] = "moe_norm"
        g.ops.extend(routing)
        g.weights["expert_up"] = ([e, i, h], "BF16")
        g.weights["expert_down"] = ([e, h, i], "BF16")
        g.op(
            "routed",
            "routed_relu2_experts_checked",
            "routed_relu2_experts_checked_bf16",
            {"hidden": "moe_norm", "ids": "indices", "route_weights": "route_weights"},
            h,
            {
                "rows": rows,
                "width": h,
                "inner": i,
                "experts": e,
                "top_k": k,
                "hidden_elements": rows * h,
                "id_elements": rows * k,
                "route_elements": rows * k,
                "up_bytes": 2 * e * h * i,
                "down_bytes": 2 * e * h * i,
                "output_elements": rows * h,
                "work_elements": rows * h + i,
            },
            refs={"up": "expert_up", "down": "expert_down"},
            R=rows,
            H=h,
            I=i,
            E=e,
            K=k,
            W=rows * h + i,
        )
        project("shared_up", "moe_norm", m + "mixer.shared_experts.up_proj.weight", h, s)
        g.op(
            "activated",
            "relu2_rows_checked",
            "relu2_rows_checked_f32",
            {"input": "shared_up"},
            s,
            {"rows": rows, "width": s, "input_elements": rows * s, "output_elements": rows * s},
            R=rows,
            C=s,
        )
        project("shared", "activated", m + "mixer.shared_experts.down_proj.weight", s, h)
        g.add("mixed", "routed", "shared", h)
        g.add("out", source, "mixed", h)

    if target:
        from version.v8.scripts.nemotron_schedule_v8 import (
            backbone_layers,
            mixed_weights,
        )

        if mixed_weights(c):
            raise ValueError("mixed-precision backbone mapping is unavailable")
        if (
            type(c.get("num_hidden_layers")) is not int
            or not 1 <= c["num_hidden_layers"] <= 512
            or not (c.get("layers_block_type") or c.get("hybrid_override_pattern"))
        ):
            raise ValueError("expected an explicit Lightning backbone schedule")
        if c.get("use_bias", False) is not False or c.get("mamba_ssm_cache_dtype", "float32") != "float32":
            raise ValueError("unsupported Lightning bias or recurrent state precision")
        schedule = backbone_layers(c, c["num_hidden_layers"])
        parent = g
        source = "embedding"
        for layer, kind in enumerate(schedule):
            prefix = f"backbone.layers.{layer}."
            g = Graph("block", rows, h, heads, i)
            del g.buffers["input"]
            if kind == "attention":
                attention(prefix, "stream")
                output = "attn_residual"
            elif kind == "moe":
                moe(prefix, "stream")
                output = "out"
            elif kind == "mamba":
                norm("pre_scan", "stream", prefix + "norm.weight")
                _mamba(g, c, prefix, project, rows)
                output = "out"
            else:
                raise ValueError(f"unsupported Lightning layer {kind}")
            source = _append_layer(parent, g, source, layer, output)
        g = parent
        norm("draft_hidden", source, "backbone.norm_f.weight")
    else:
        norm("enorm", "embedding", a + "enorm.weight")
        norm("hnorm", "external:hidden", a + "hnorm.weight")
        g.op(
            "joined",
            "concat_feature_rows_checked",
            "concat_feature_rows_checked_f32",
            {"left": "enorm", "right": "hnorm"},
            2 * h,
            {
                "rows": rows,
                "left_width": h,
                "right_width": h,
                "width": 2 * h,
                "left_elements": rows * h,
                "right_elements": rows * h,
                "output_elements": rows * 2 * h,
            },
            R=rows,
            L=h,
            C=h,
            J=2 * h,
        )
        project("fused", "joined", a + "eh_proj.weight", 2 * h, h)
        attention(a, "fused")
        moe("mtp.layers.1.", "attn_residual")
        norm("draft_hidden", "out", "mtp.layers.1.final_layernorm.weight")
    project("draft_logits", "draft_hidden", "lm_head.weight", h, v)
    g.buffers["proposal"] = {"shape": [1]}
    g.ops.append(
        {
            "id": "proposal",
            "op": "argmax_last_row_checked",
            "kernel": "audio_argmax_last_row_checked_f32",
            "returns_status": True,
            "graph_slots": {"inputs": {"values": "draft_logits"}, "outputs": {"index": "proposal"}},
            "params": {
                "R": rows,
                "C": v,
                "call_constants": {
                    "values_elements": rows * v,
                    "rows": rows,
                    "channels": v,
                    "row_stride": v,
                    "selected_elements": 1,
                },
            },
        }
    )
    if target and rows == 2:
        import copy

        first = copy.deepcopy(g.ops[-1])
        first["id"] = "verified"
        first["graph_slots"]["outputs"]["index"] = "verified"
        first["params"].update(R=1)
        first["params"]["call_constants"].update(rows=1, values_elements=v)
        g.buffers["verified"] = {"shape": [1]}
        g.ops.append(first)
    config = {
        "num_layers": 1,
        "embed_dim": h,
        "num_heads": heads,
        "num_kv_heads": kv,
        "head_dim": d,
        "intermediate_size": i,
        "context_length": capacity or rows,
        "max_seq_len": capacity or rows,
        "vocab_size": v,
        "activation_buffer_dtypes": {
            key: (
                "bf16"
                if key == "embedded"
                else "i32"
                if key in ("draft_ids", "ranges", "proposal", "verified") or key.endswith("indices")
                else "fp32"
            )
            for key in g.buffers
        },
    }
    return g.finish().circuit, config, g.weights


def load_weights(directory, declarations):
    """Load only MTP, embedding and head tensors from an indexed Lightning checkpoint."""
    from pathlib import Path

    import numpy as np
    from safetensors import safe_open

    from version.v8.scripts.strict_json_v8 import load_unique_json

    directory = Path(directory).resolve()
    index = load_unique_json(directory / "model.safetensors.index.json")["weight_map"]
    bindings = {}
    for key, (shape, dtype) in declarations.items():
        if key in ("expert_up", "expert_down"):
            role = key.removeprefix("expert_")
            for j in range(shape[0]):
                bindings[f"mtp.layers.1.mixer.experts.{j}.{role}_proj.weight"] = (key, j)
        else:
            bindings[key] = (key, None)
    if {key for key in index if key.startswith("mtp.")} != {
        key for key in bindings if key.startswith("mtp.")
    }:
        raise ValueError("incomplete or unexpected Lightning MTP tensors")
    weights = {}
    by_shard = {}
    for name in bindings:
        shard = index[name]
        if not shard.endswith(".safetensors") or Path(shard).name != shard:
            raise ValueError("invalid Lightning shard path")
        by_shard.setdefault(shard, []).append(name)
    for shard, names in by_shard.items():
        with safe_open(directory / shard, framework="pt", device="cpu") as f:
            for name in names:
                key, j = bindings[name]
                shape, dtype = declarations[key]
                t = f.get_slice(name)
                expected = shape if j is None else shape[1:]
                storage = "F32" if name.endswith("e_score_correction_bias") else "BF16"
                if t.get_shape() != expected or t.get_dtype() != storage:
                    raise ValueError(f"invalid Lightning tensor {name}")
                tensor = f.get_tensor(name)
                if dtype == "F32":
                    weights[key] = tensor.float().numpy()
                else:
                    import torch

                    bits = tensor.view(torch.uint16).numpy()
                    if j is None:
                        weights[key] = bits
                    else:
                        if key not in weights:
                            weights[key] = np.empty(shape, dtype=np.uint16)
                        weights[key][j] = bits
    return weights


def compile_draft(folder, config, rows, weights):
    """Compile one fixed prefix length. Each session owns a mutable, serialized arena."""
    import numpy as np

    from version.v8.scripts.compile_checked_bundle_v8 import (
        compile_checked_weight_graph,
    )

    graph, source, declarations = build_mtp(
        config, rows, packed=weights["lm_head.weight"].dtype == np.uint16
    )
    width, vocab = config["hidden_size"], config["vocab_size"]
    run, arena, view, _library = compile_checked_weight_graph(
        folder, graph, weights, declarations, source_config=source, file_backed=True
    )
    view("ranges", np.int32)[:] = [(0, end, end, end) for end in range(1, rows + 1)]

    def propose(ids, hidden):
        if len(ids) != rows or any(type(token) is not int or not 0 <= token < vocab for token in ids):
            raise ValueError("invalid Lightning token IDs")
        if hidden.shape != (rows, width) or hidden.dtype != np.float32 or not np.isfinite(hidden).all():
            raise ValueError("expected finite FP32 target states aligned with draft IDs")
        view("draft_ids", np.int32)[:] = ids
        view("hidden")[:] = hidden
        status = run(arena, len(arena))
        if status:
            raise RuntimeError(f"generated MTP returned {status}")
        return int(view("proposal", np.int32)[0])

    return propose, view


def _append_layer(parent, block, source, layer, output):
    """Give each layer separate activations and bind its residual input to the previous layer."""
    prefix = f"l{layer}__"

    def rename(key):
        return prefix + key if key in ("expert_up", "expert_down") else key

    for key, spec in block.weights.items():
        parent.weights[rename(key)] = spec
    for key, spec in block.buffers.items():
        parent.buffers[prefix + key] = spec
    for node in block.ops:
        node["id"] = prefix + node["id"]
        for side in node["graph_slots"].values():
            for port, key in side.items():
                if key == "stream":
                    side[port] = source
                elif key.startswith("external:"):
                    side[port] = "external:" + prefix + key[9:]
                else:
                    side[port] = prefix + key
        if "weight_refs" in node:
            node["weight_refs"] = {k: rename(v) for k, v in node["weight_refs"].items()}
        parent.ops.append(node)
    return prefix + output


def _append_attention(g, heads, kv, d, capacity, rows):
    for name in ("cache_k", "cache_v"):
        g.buffers[name] = {"shape": [kv, capacity, d], "lifetime": "sequence", "mutable": True}
    g.buffers.update(
        scores={"shape": [heads, capacity]},
        staged={"shape": [heads, d]},
        context={"shape": [rows, heads * d]},
    )
    cache = {"cache_k": "external:cache_k", "cache_v": "external:cache_v"}
    g.ops.append(
        {
            "id": "context",
            "op": "attention_decode_append_checked",
            "kernel": "attention_decode_append_entry_position_checked_f32"
            if rows == 1
            else "attention_decode_append_pair_checked_f32",
            "returns_status": True,
            "graph_slots": {
                "inputs": dict(q="q", k_new="k", v_new="v", **cache),
                "outputs": dict(work_scores="scores", staged="staged", out="context", **cache),
            },
            "params": {
                "H": heads,
                "KV": kv,
                "S": capacity,
                "D": d,
                "call_constants": {
                    "heads": heads,
                    "kv_heads": kv,
                    "head_dim": d,
                    "cache_capacity": capacity,
                    "q_elements": rows * heads * d,
                    "k_new_elements": rows * kv * d,
                    "v_new_elements": rows * kv * d,
                    "k_cache_elements": kv * capacity * d,
                    "v_cache_elements": kv * capacity * d,
                    "score_elements": heads * capacity,
                    "staged_output_elements": heads * d,
                    "output_elements": rows * heads * d,
                },
            },
        }
    )


def _mamba(g, c, prefix, project, rows):
    h = c["hidden_size"]
    heads, dim, groups, rank, kernel = (
        c[key] for key in ("mamba_num_heads", "mamba_head_dim", "n_groups", "ssm_state_size", "conv_kernel")
    )
    if (
        any(type(n) is not int or n < 1 for n in (heads, dim, groups, rank, kernel))
        or heads % groups
        or heads > 1024
        or dim > 256
        or kernel > 64
        or rank > 512
        or c["use_conv_bias"] is not True
        or c["mamba_proj_bias"] is not False
        or c["mamba_hidden_act"] != "silu"
    ):
        raise ValueError("unsupported Mamba2 geometry")
    floor = c["time_step_min"]
    if type(floor) not in (int, float) or not math.isfinite(floor) or floor < 0:
        raise ValueError("invalid Mamba2 time step")
    inner = heads * dim
    conv = inner + 2 * groups * rank
    width = inner + conv + heads
    state = conv * kernel + inner * rank
    params = conv * kernel + conv + heads * 3 + inner
    work = state + conv + heads + 2 * inner
    project("in_proj", "pre_scan", prefix + "mixer.in_proj.weight", h, width)
    g.buffers["mamba_state"] = {"shape": [rows * state], "lifetime": "sequence", "mutable": True}
    g.buffers["scan"] = {"shape": [rows, inner]}
    g.ops.append(
        {
            "id": "scan",
            "op": "mamba2_step_checked",
            "kernel": "mamba2_step_checked_f32",
            "returns_status": True,
            "graph_slots": {
                "inputs": {"projected": "in_proj", "state": "external:mamba_state"},
                "outputs": {"output": "scan", "state": "external:mamba_state"},
            },
            "weight_refs": {"params": g.weight(prefix + "mixer.params", params)},
            "params": {
                "P": rows * width,
                "A": params,
                "S": rows * state,
                "I": rows * inner,
                "W": work,
                "H": heads,
                "D": dim,
                "G": groups,
                "R": rank,
                "K": kernel,
                "dt_min": c["time_step_min"],
                "eps": c["layer_norm_epsilon"],
                "call_constants": {
                    "projected_elements": rows * width,
                    "params_elements": params,
                    "state_elements": rows * state,
                    "output_elements": rows * inner,
                    "work_elements": work,
                    "heads": heads,
                    "dim": dim,
                    "groups": groups,
                    "rank": rank,
                    "kernel": kernel,
                },
            },
        }
    )
    project("mix", "scan", prefix + "mixer.out_proj.weight", inner, h)
    g.add("out", "stream", "mix", h)
