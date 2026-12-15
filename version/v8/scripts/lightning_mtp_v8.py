"""Checked Nemotron-H one-step MTP circuit. Caller supplies aligned target states."""

import math

from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_conversion, bf16_weight_lookup
from version.v8.scripts.checked_circuit_authoring_v8 import Graph, linear, sigmoid_router_graph


def build_mtp(c, rows):
    """Compute causal prefix draft logits and the final greedy proposal."""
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
    ):
        raise ValueError("invalid Lightning MTP geometry")
    eps, scale = c["layer_norm_epsilon"], c["routed_scaling_factor"]
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in (eps, scale)):
        raise ValueError("invalid Lightning normalization or route scale")
    a, m = "mtp.layers.0.", "mtp.layers.1."
    g = Graph("lightning_mtp", rows, h, heads, i)
    del g.buffers["input"]
    g.buffers.update(
        draft_ids={"shape": [rows]},
        hidden={"shape": [rows, h]},
        ranges={"shape": [rows, 4]},
        embedded={"shape": [rows, h]},
        embedding={"shape": [rows, h]},
    )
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
            dict(
                rows=rows,
                width=h,
                input_elements=rows * h,
                input_stride=h,
                gamma_elements=h,
                output_elements=rows * h,
                output_stride=h,
            ),
            refs={"gamma": g.weight(weight, h)},
            R=rows,
            C=h,
            eps=eps,
        )

    def project(name, source, weight, width, channels):
        # Keep FP32 activations through residuals and projection boundaries.
        g.weight(weight, channels, width)
        node = linear(name, source, name, width, channels, rows, weight.removesuffix(".weight"))
        node.update(op="linear_rows_checked_no_bias", kernel="linear_rows_checked_no_bias_f32")
        del node["weight_refs"]["bias"]
        del node["params"]["call_constants"]["linear_bias_elements"]
        g.buffers[name] = {"shape": [rows, channels]}
        g.ops.append(node)

    norm("enorm", "embedding", a + "enorm.weight")
    norm("hnorm", "external:hidden", a + "hnorm.weight")
    g.op(
        "joined",
        "concat_feature_rows_checked",
        "concat_feature_rows_checked_f32",
        {"left": "enorm", "right": "hnorm"},
        2 * h,
        dict(
            rows=rows,
            left_width=h,
            right_width=h,
            width=2 * h,
            left_elements=rows * h,
            right_elements=rows * h,
            output_elements=rows * 2 * h,
        ),
        R=rows,
        L=h,
        C=h,
        J=2 * h,
    )
    project("fused", "joined", a + "eh_proj.weight", 2 * h, h)
    norm("attn_norm", "fused", a + "norm.weight")
    for key, count in (("q", heads), ("k", kv), ("v", kv)):
        project(key, "attn_norm", a + "mixer." + key + "_proj.weight", h, count * d)
    # Nemotron-H attention uses unrotated grouped queries.
    qn, kn = rows * heads * d, rows * kv * d
    g.op(
        "context",
        "attention_ranges_checked",
        "attention_ranges_checked_f32",
        {"query": "q", "key": "k", "value": "v", "ranges": "external:ranges"},
        heads * d,
        dict(
            query_elements=qn,
            key_elements=kn,
            value_elements=kn,
            output_elements=qn,
            scratch_elements=qn + rows,
            range_elements=rows * 4,
            query_tokens=rows,
            memory_tokens=rows,
            heads=heads,
            kv_heads=kv,
            head_dim=d,
        ),
        Q=rows,
        S=rows,
        H=heads,
        G=kv,
        D=d,
        X=qn + rows,
        scale=d**-0.5,
    )
    project("attention", "context", a + "mixer.o_proj.weight", heads * d, h)
    g.add("attn_residual", "fused", "attention", h)
    norm("moe_norm", "attn_residual", m + "norm.weight")
    router, _, weights = sigmoid_router_graph(
        "gate", rows, h, e, k, scale, m + "mixer.gate.weight", m + "mixer.gate.e_score_correction_bias"
    )
    g.weights.update(weights)
    g.buffers.update({key: spec for key, spec in router["activation_buffers"].items() if key != "hidden"})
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
        dict(
            rows=rows,
            width=h,
            inner=i,
            experts=e,
            top_k=k,
            hidden_elements=rows * h,
            id_elements=rows * k,
            route_elements=rows * k,
            up_bytes=2 * e * h * i,
            down_bytes=2 * e * h * i,
            output_elements=rows * h,
            work_elements=rows * h + i,
        ),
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
        dict(rows=rows, width=s, input_elements=rows * s, output_elements=rows * s),
        R=rows,
        C=s,
    )
    project("shared", "activated", m + "mixer.shared_experts.down_proj.weight", s, h)
    g.add("mixed", "routed", "shared", h)
    g.add("out", "attn_residual", "mixed", h)
    norm("draft_hidden", "out", m + "final_layernorm.weight")
    project("draft_logits", "draft_hidden", "lm_head.weight", h, v)
    g.buffers["proposal"] = {"shape": [1]}
    g.ops.append(
        dict(
            id="proposal",
            op="argmax_last_row_checked",
            kernel="audio_argmax_last_row_checked_f32",
            returns_status=True,
            graph_slots=dict(inputs={"values": "draft_logits"}, outputs={"index": "proposal"}),
            params=dict(
                R=rows,
                C=v,
                call_constants=dict(
                    values_elements=rows * v, rows=rows, channels=v, row_stride=v, selected_elements=1
                ),
            ),
        )
    )
    config = dict(
        num_layers=1,
        embed_dim=h,
        num_heads=heads,
        num_kv_heads=kv,
        head_dim=d,
        intermediate_size=i,
        context_length=rows,
        max_seq_len=rows,
        vocab_size=v,
        activation_buffer_dtypes=dict(
            dict.fromkeys(g.buffers, "fp32"),
            embedded="bf16",
            draft_ids="i32",
            ranges="i32",
            indices="i32",
            proposal="i32",
        ),
    )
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
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    graph, source, declarations = build_mtp(config, rows)
    width, vocab = config["hidden_size"], config["vocab_size"]
    run, arena, view, library = compile_checked_weight_graph(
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
