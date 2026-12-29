"""Export the benchmark's one-token fp8_reference.py step as CKE operation dataflow.

The graph describes logical functions, not measured native calls. Projection
packing and restoration are folded into their respective weight bindings.
Expert IDs come from the actual per-format comparison, in step's sorted order.
"""

import argparse
import json
from pathlib import Path

from version.v8.tools.open_ir_visualizer_v8 import (
    _read_routing_comparison,
    _sha256_file,
)

PROVIDERS = {
    "fp8": "torch.matmul",
    "iq1_s": "linear_rows_iq1_s_checked_f32",
    "iq2_xxs": "linear_rows_iq2_xxs_checked_f32",
    "iq3_xxs": "linear_rows_iq3_xxs_checked_f32",
}


def build(trace):
    formats = trace["formats"]
    if len(trace["tokens"]) != 1 or not formats.keys() <= PROVIDERS.keys():
        raise ValueError("Expected one token and supported projection formats")
    for layers in formats.values():
        if len(layers) != 72 or any(
            ids != []
            if i < 4
            else len(ids) != 1 or len(ids[0]) != 8 or max(ids[0]) >= 512
            for i, ids in enumerate(layers)
        ):
            raise ValueError("Expected four dense layers and 68 top-eight MoE layers")

    ops = []
    layer, section, scope = -1, "header", "step / input"

    def op(name, function, inputs, *, weight=None, dtype="fp32", variants=None):
        idx = len(ops)
        ports = {}
        for key, source in inputs.items():
            if isinstance(source, str):
                ports[key] = {"from": source}
            else:
                output = ops[source]["dataflow"]["outputs"]["out"]
                ports[key] = dict(output, from_op=source, from_output="out")
        entry = {
            "op_id": idx,
            "layer": layer,
            "section": section,
            "scope": scope,
            "op": name,
            "kernel": function,
            "dataflow": {
                "inputs": ports,
                "outputs": {"out": {"tensor": f"t{idx}", "dtype": dtype}},
            },
        }
        if weight:
            entry["weights"] = {"weight": {"name": weight}}
        if variants:
            entry["variants"] = variants
        ops.append(entry)
        return idx

    x = op(
        "embedding_lookup",
        "embedding_forward_bf16_fp32",
        {"ids": "token IDs"},
        weight="model.word_embeddings.weight",
    )
    section = "body"
    for layer in range(72):
        prefix = f"model.layers.{layer}."
        attn = prefix + "attention."
        scope = "step / attention input"
        z = op(
            "rmsnorm", "fp8_reference.norm", {"x": x}, weight=prefix + "input_layernorm.weight"
        )

        def project(name, source=z, attn=attn):
            return op(
                name, "torch.matmul", {"x": source}, weight=attn + name + ".weight"
            )

        if layer % 8 != 7:
            qkv = []
            for p in "qkv":
                scope = f"step / kda / conv({p})"
                raw = project(p + "_proj")
                window = op(
                    "conv_history",
                    "torch.cat",
                    {"history": f"cache.{layer}.{p}", "current": raw},
                )
                op("save_history", "torch.clone", {"last_three": window})
                conv = op(
                    "causal_conv1d",
                    "torch.unfold + sum",
                    {"window": window},
                    weight=attn + p + "_conv1d.weight",
                )
                activation = op("silu", "torch.nn.functional.silu", {"x": conv})
                if p != "v":
                    activation = op("l2_normalize", "torch.rsqrt", {"x": activation})
                qkv.append(activation)
            q, k, v = qkv
            scope = "step / kda / recurrent update"
            f = op(
                "dt_bias",
                "torch.add",
                {"x": project("f_proj")},
                weight=attn + "dt_bias",
            )
            decay = op("decay", "torch.exp + sigmoid", {"f": f}, weight=attn + "A_log")
            beta = op("beta", "torch.sigmoid", {"b": project("b_proj")})
            prev = op(
                "decay_state",
                "torch.mul",
                {"state": f"cache.{layer}.s", "decay": decay},
            )
            delta = op(
                "delta",
                "torch.sum + sub + mul",
                {"state": prev, "k": k, "v": v, "beta": beta},
            )
            state = op(
                "update_state",
                "torch.add + mul",
                {"state": prev, "k": k, "delta": delta},
            )
            output = op("read_state", "torch.sum + scale", {"state": state, "q": q})
            scope = "step / kda / output"
            out = op(
                "rmsnorm", "fp8_reference.norm", {"x": output}, weight=attn + "o_norm.weight"
            )
            gate = op("output_gate", "torch.sigmoid", {"x": project("g_proj")})
            out = project(
                "o_proj", op("gated_output", "torch.mul", {"x": out, "gate": gate})
            )
        else:
            scope = "step / mla / query"
            qa = project("q_a_proj")
            q = project(
                "q_b_proj",
                op(
                    "rmsnorm",
                    "fp8_reference.norm",
                    {"x": qa},
                    weight=attn + "q_a_layernorm.weight",
                ),
            )
            scope = "step / mla / key and value"
            kv = project("kv_a_proj_with_mqa")
            latent = op("latent", "torch.split", {"kv": kv})
            kvb = project(
                "kv_b_proj",
                op(
                    "rmsnorm",
                    "fp8_reference.norm",
                    {"x": latent},
                    weight=attn + "kv_a_layernorm.weight",
                ),
            )
            scope = "step / mla / rotary and cache"
            theta = op(
                "rope_angles", "torch.arange + pow", {"position": "KV cache length"}
            )
            query = op("query_rope", "mla.rope + torch.cat", {"q": q, "theta": theta})
            key = op(
                "key_rope",
                "mla.rope + torch.cat",
                {"k": kvb, "rotary": kv, "theta": theta},
            )
            keys = op(
                "key_cache", "mla.cache", {"new": key, "past": f"cache.{layer}.k"}
            )
            values = op(
                "value_cache", "mla.cache", {"new": kvb, "past": f"cache.{layer}.v"}
            )
            scope = "step / mla / attention"
            scores = op(
                "attention_scores", "torch.einsum + scale", {"q": query, "k": keys}
            )
            probs = op(
                "causal_softmax",
                "torch.masked_fill + softmax",
                {"scores": scores, "position": "KV cache length"},
            )
            context = op(
                "attention_values", "torch.einsum", {"probs": probs, "v": values}
            )
            gate = op("output_gate", "torch.sigmoid", {"x": project("g_proj")})
            out = project(
                "dense", op("gated_output", "torch.mul", {"x": context, "gate": gate})
            )

        scope = "step / residual"
        x = op("residual_add", "torch.add", {"a": out, "b": x})
        z = op(
            "rmsnorm",
            "fp8_reference.norm",
            {"x": x},
            weight=prefix + "post_attention_layernorm.weight",
        )

        def ffn(source, part, clamp, slot=None, prefix=prefix, layer=layer):
            def linear(role, value):
                name = role + "_proj"
                if slot is None:
                    return op(
                        name,
                        "fp8_reference.dense / torch.matmul",
                        {"x": value},
                        weight=prefix + part + name + ".weight",
                    )
                variants = {}
                for fmt, layers in formats.items():
                    expert = sorted(layers[layer][0])[slot]
                    variants[fmt] = {
                        "kernel": PROVIDERS[fmt],
                        "scope": f"step / ffn / expert {expert}",
                        "weights": {
                            "weight": {
                                "name": f"{prefix}mlp.experts.{expert}.{name}.weight",
                                "dtype": fmt.upper(),
                            }
                        },
                    }
                return op(name, "fp8_reference.ffn", {"x": value}, variants=variants)

            g = linear("gate", source)
            u = linear("up", source)
            if clamp:
                g = op("gate_limit_10", "torch.clamp_max", {"gate": g})
                u = op("up_limit_10", "torch.clamp", {"up": u})
            act = op("swiglu", "torch.nn.functional.silu + mul", {"gate": g, "up": u})
            return linear("down", act)

        if layer < 4:
            scope = "step / ffn / dense"
            y = ffn(z, "mlp.", False)
        else:
            scope = "step / route"
            logits = op(
                "router_logits",
                "torch.matmul",
                {"x": z},
                weight=prefix + "mlp.gate.weight",
            )
            route = op(
                "grouped_sigmoid_top8",
                "grouped_sigmoid_router_checked_f32",
                {"logits": logits},
                weight=prefix + "mlp.gate.expert_bias",
                dtype="ids + weights",
            )
            scope = "step / ffn / shared"
            y = ffn(z, "mlp.shared_experts.", layer >= 64)
            for slot in range(8):
                scope = f"step / ffn / routed slot {slot}"
                start = len(ops)
                inp = op(
                    "select_expert",
                    "torch.where + index",
                    {"hidden": z, "routes": route},
                )
                down = ffn(inp, "", layer >= 65, slot)
                y = op(
                    "weighted_accumulate",
                    "torch.mul + add",
                    {"sum": y, "down": down, "routes": route},
                )
                for entry in ops[start:]:
                    if "variants" not in entry:
                        entry["variants"] = {
                            fmt: {
                                "scope": f"step / ffn / expert {sorted(layers[layer][0])[slot]}"
                            }
                            for fmt, layers in formats.items()
                        }
        scope = "step / residual"
        x = op("residual_add", "torch.add", {"a": y, "b": x})

    layer, section, scope = -1, "footer", "step / output"
    x = op("rmsnorm", "fp8_reference.norm", {"x": x}, weight="model.norm.weight")
    op("logits", "torch.matmul", {"x": x}, weight="lm_head.weight")
    return {"schema": "cke.function_graph.v1", "ops": ops}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    db = run / "comparison.sqlite3"
    graph = build(_read_routing_comparison(db))
    graph["ledger_sha256"] = _sha256_file(db)
    (run / "function_graph.json").write_text(json.dumps(graph, separators=(",", ":")))
    print(len(graph["ops"]), "logical operations")
