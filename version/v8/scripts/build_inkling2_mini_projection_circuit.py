"""Bounded Inkling layer-6 projection replay circuits using checked providers."""

from pathlib import Path
import re

from version.v8.scripts.checked_circuit_authoring_v8 import linear

SOURCE_REVISION = "ed40e7da625f594fc9c4990f5f66be24873c22d7"
BASE_REVISION = "b733a3f3232b24bf3f8015d80ca16705d972d40a"
TRANSFORMERS_REVISION = "046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3"
LAYER = "model.llm.layers.6."
MAX_CONTEXT_CAPACITY = 131072
_PROVIDER_HEADER = Path(__file__).resolve().parents[3] / "include/ckernel_transformer_rows_checked.h"
_row_bounds = re.findall(
    r"^#define CHECKED_ROUTED_EXPERT_MAX_ROWS ([1-9][0-9]*)$",
    _PROVIDER_HEADER.read_text(encoding="utf-8"),
    re.MULTILINE,
)
if len(_row_bounds) != 1:
    raise ValueError(f"expected one checked routed expert row limit in {_PROVIDER_HEADER}")
MAX_FIXED_TOKEN_ROWS = int(_row_bounds[0])


def _project(name, source, width, channels, tokens, weight, *, weight_prefix=LAYER):
    op = linear(name, source, name, width, channels, tokens, "unused")
    op.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32",
              weight_refs={"weight": weight_prefix + weight})
    del op["params"]["call_constants"]["linear_bias_elements"]
    return op


def _graph(kind, tokens, width, shapes, ops, *, layer=6, scope=None, cache_capacity=None):
    if type(tokens) is not int or not 1 <= tokens <= MAX_FIXED_TOKEN_ROWS:
        raise ValueError(f"expected 1..{MAX_FIXED_TOKEN_ROWS} fixed token rows")
    if any(type(n) is not int or not 1 <= n <= (cache_capacity if cache_capacity and key.startswith("cache_")
                                               and axis == 1 else 8192)
           for key, shape in shapes.items() for axis, n in enumerate(shape)):
        raise ValueError("unsupported projection geometry")
    name = f"inkling2_mini_layer{layer}_{kind}_fp32"
    checks = {}
    for op in ops:
        operation = op["id"]
        checks[operation] = {
            "section": "body", "template_op_id": operation, "op": op["op"],
            "checkpoints": [{
                "id": f"inkling2.layer{layer}.{kind}.{operation}", "producer": operation,
                "tensor": operation, "logical_layout": "token_major_contiguous",
                "axis_names": ["token", "channel"], "storage_dtype": "fp32",
            }],
        }
    return {
        "version": 3, "name": name, "family": "bounded_graph", "checked_native_entry": True,
        "contract": {
            "runtime_invariants": {
                "inference_only": True, "tokens": tokens, "width": width, "heads": 1, "mult": 1,
                "scope": scope or "supplied projection operands, FP32 output, isolated layer-6 component",
            },
            "provenance": {"checkpoint_revision": SOURCE_REVISION, "transformers_revision": TRANSFORMERS_REVISION},
        },
        "activation_buffers": {key: {"shape": shape} for key, shape in shapes.items()},
        "activation_bindings": {key: key for key in shapes},
        "native_entry": {
            "function": f"ck_{name}",
            "params": [{"c_type": "uint8_t *", "name": "arena"}, {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["block"],
        "block_types": {"block": {
            "sequence": ["header", "body", "footer"], "header": [], "footer": [],
            "body": {"type": "dense", "ops": ops},
        }},
        "semantic_checkpoints": {
            "schema": "cke.semantic_checkpoint_contract", "schema_version": 1,
            "exports": checks,
        },
    }


def attention_projections(tokens=8, width=2304, q=3072, kv=1024, relative=384, heads=24):
    """Q/K/V, relative-logit and sink projections from supplied normalized rows."""
    bindings = {
        "q": ("query_input", q, "attn.wq_du.weight"),
        "k": ("key_input", kv, "attn.wk_dv.weight"),
        "v": ("value_input", kv, "attn.wv_dv.weight"),
        "relative": ("query_input", relative, "attn.wr_du.weight"),
        "sink": ("query_input", heads, "attn.attn_sink_proj.weight"),
    }
    shapes = {key: [tokens, width] for key in ("query_input", "key_input", "value_input")}
    ops = []
    for name, (source, channels, weight) in bindings.items():
        ops.append(_project(name, "external:" + source, width, channels, tokens, weight))
        shapes[name] = [tokens, channels]
    return _graph("attention_projections", tokens, width, shapes, ops)


def controller_gates(tokens=8, width=2304, rank=64):
    """Query-controller forget and gain gates from the supplied bottleneck."""
    shapes = {"bottleneck": [tokens, rank]}
    ops = []
    for gate in ("forget", "gain"):
        projection = gate + "_logits"
        ops.append(_project(projection, "external:bottleneck", rank, width, tokens,
                            f"controllers.attn.{gate}_weight"))
        shapes[projection] = shapes[gate] = [tokens, width]
        ops.append({
            "id": gate, "op": "tanh_strided_checked", "kernel": "tanh_strided_f32_checked",
            "returns_status": True,
            "graph_slots": {"inputs": {"input": projection}, "outputs": {"output": gate}},
            "params": {"R": tokens, "C": width, "call_constants": {
                "tanh_input_elements": tokens * width, "tanh_input_stride": width,
                "tanh_output_elements": tokens * width, "tanh_output_stride": width,
                "tanh_rows": tokens, "tanh_columns": width,
            }},
        })
    return _graph("controller_gates", tokens, width, shapes, ops)


def causal_kv_replay(prefill_tokens=8, width=2304, kv_width=1024, taps=4,
                     slots=(6, 24, 36), kv_heads=8, key_clip=22.627416997969522, *, cache_capacity=None):
    """K/V projections with independent caller-owned convolution histories."""
    if type(taps) is not int or not 2 <= taps <= 256:
        raise ValueError("unsupported convolution tap count")
    if not slots or len(set(slots)) != len(slots) or any(type(s) is not int or s < 0 for s in slots):
        raise ValueError("each pass needs an independent state slot")

    if type(kv_heads) is not int or kv_heads < 1 or kv_width % kv_heads:
        raise ValueError("K/V widths must partition into whole heads")
    dim = kv_width // kv_heads
    capacity = prefill_tokens + 1 if cache_capacity is None else cache_capacity
    if type(capacity) is not int or not prefill_tokens < capacity <= MAX_CONTEXT_CAPACITY:
        raise ValueError("invalid Inkling KV capacity")
    ops, shapes, segments, state_buffers = [], {}, [], []
    for slot in slots:
        for kind in ("k", "v"):
            history = f"history_{kind}_{slot}"
            shapes[history] = [taps - 1, kv_width]
            cache = f"cache_{kind}_{slot}"
            shapes[cache] = [kv_heads, capacity, dim]
            state_buffers.extend((history, cache))
        for phase, rows in (("prefill", prefill_tokens), ("append", 1)):
            entry = f"inkling2_{phase}_slot{slot}"
            for kind in ("k", "v"):
                source, projection, output = (f"{entry}_{kind}_{suffix}" for suffix in
                                             ("input", "projection", "output"))
                history = f"history_{kind}_{slot}"
                shapes[source] = [rows, width]
                shapes[projection] = shapes[output] = [rows, kv_width]
                ops.append(_project(projection, "external:" + source, width, kv_width, rows,
                                    f"attn.w{kind}_dv.weight"))
                ops.append({
                    "id": output, "op": "causal_depthwise_residual_checked",
                    "kernel": "causal_depthwise_residual_checked_f32", "returns_status": True,
                    "graph_slots": {
                        "inputs": {"input": projection, "history": "external:" + history},
                        "outputs": {"output": output, "history": "external:" + history},
                    },
                    "weight_refs": {"weight": LAYER + f"attn.{kind}_sconv.weight"},
                    "params": {
                        "T": rows, "C": kv_width, "K": taps, "H": taps - 1, "N": kv_width,
                        "call_constants": {
                            "input_elements": rows * kv_width, "weight_elements": taps * kv_width,
                            "history_elements": (taps - 1) * kv_width, "output_elements": rows * kv_width,
                            "tokens": rows, "channels": kv_width, "taps": taps, "history_rows": taps - 1,
                        },
                    },
                })
            commit = f"{entry}_commit_kv"
            cache_bindings = {f"cache_{kind}": f"external:cache_{kind}_{slot}" for kind in ("k", "v")}
            ops.append({
                "id": commit, "op": "kv_cache_l2_rms_append_checked", "kernel": "kv_cache_l2_rms_append_checked_f32",
                "returns_status": True,
                "graph_slots": {
                    "inputs": {"k": f"{entry}_k_output", "v": f"{entry}_v_output", **cache_bindings},
                    "outputs": cache_bindings,
                },
                "params": {"T": rows, "KV": kv_heads, "D": dim, "S": capacity,
                           "key_clip": key_clip, "epsilon": 1e-6, "call_constants": {
                    "key_elements": rows * kv_width, "value_elements": rows * kv_width,
                    "k_cache_elements": capacity * kv_width, "v_cache_elements": capacity * kv_width,
                    "tokens": rows, "heads": kv_heads, "dim": dim, "capacity": capacity,
                    "position": 0 if phase == "prefill" else prefill_tokens,
                }},
            })
            segments.append({"function": f"ck_{entry}", "last_op": commit})
    graph = _graph("causal_kv", prefill_tokens, width, shapes, ops, cache_capacity=capacity)
    scope = graph["contract"]["runtime_invariants"]
    scope["scope"] = "supplied K/V input rows through FP32 projection, static convolution, normalization and KV storage"
    scope["state_slots"] = list(slots)
    graph["native_entry"]["segments"] = segments
    for buffer in state_buffers:
        graph["activation_buffers"][buffer]["lifetime"] = "sequence"
    exports = graph["semantic_checkpoints"]["exports"]
    for segment in segments:
        # Cache writes use the explicit state buffers, rather than a tensor
        # named after the operation. Compare their logical extents in replay.
        del exports[segment["last_op"]]
    return graph


def relative_attention_replay(prefill_tokens=8, width=2304, kv_width=1024, taps=4,
                              slots=(6, 24, 36), kv_heads=8, query_heads=24,
                              band=1024, window=1024, *, cache_capacity=None):
    """Read the generated cache through causal GQA with relative logits and sinks."""
    graph = causal_kv_replay(prefill_tokens=prefill_tokens, width=width, kv_width=kv_width,
                             taps=taps, slots=slots, kv_heads=kv_heads, cache_capacity=cache_capacity)
    if (any(type(value) is not int for value in (query_heads, band, window))
            or not 1 <= query_heads <= 256 or query_heads % kv_heads
            or not 1 <= band <= 16384 or not 0 <= window <= 16384):
        raise ValueError("unsupported attention geometry")
    dim = kv_width // kv_heads
    capacity = prefill_tokens + 1 if cache_capacity is None else cache_capacity
    ops, shapes, new_ops = graph["block_types"]["block"]["body"]["ops"], graph["activation_buffers"], {}
    for slot in slots:
        for phase, tokens in (("prefill", prefill_tokens), ("append", 1)):
            prefix = f"inkling2_{phase}_slot{slot}"
            output = prefix + "_attention"
            q, bias, sink = (prefix + "_" + port for port in ("query", "relative_band", "sink"))
            shapes.update({
                q: {"shape": [tokens, query_heads, dim]},
                bias: {"shape": [tokens, query_heads, band]},
                sink: {"shape": [tokens, query_heads]},
                output: {"shape": [tokens, query_heads, dim]},
            })
            for name in (q, bias, sink, output):
                graph["activation_bindings"][name] = name
            new_ops[prefix + "_commit_kv"] = {
                "id": output, "op": "gqa_relative_sink_checked", "kernel": "gqa_relative_sink_checked_f32",
                "returns_status": True,
                "graph_slots": {
                    "inputs": {
                        "query": "external:" + q, "key": f"external:cache_k_{slot}",
                        "value": f"external:cache_v_{slot}", "relative": "external:" + bias,
                        "sink": "external:" + sink,
                    },
                    "outputs": {"output": output},
                },
                "params": {
                    "T": tokens, "H": query_heads, "KV": kv_heads, "D": dim, "S": capacity, "B": band,
                    "call_constants": {
                        "query_elements": tokens * query_heads * dim,
                        "key_elements": capacity * kv_width, "value_elements": capacity * kv_width,
                        "relative_elements": tokens * query_heads * band, "sink_elements": tokens * query_heads,
                        "output_elements": tokens * query_heads * dim, "work_elements": tokens * query_heads * dim,
                        "tokens": tokens, "heads": query_heads, "kv_heads": kv_heads,
                        "dim": dim, "capacity": capacity, "position": 0 if phase == "prefill" else prefill_tokens,
                        "relative_extent": band, "window": window,
                    },
                },
            }

    for segment in graph["native_entry"]["segments"]:
        segment["last_op"] = new_ops[segment["last_op"]]["id"]
    graph["block_types"]["block"]["body"]["ops"] = [
        child for op in ops for child in ([op, new_ops[op["id"]]] if op["id"] in new_ops else [op])
    ]
    for op in new_ops.values():
        name = op["id"]
        graph["semantic_checkpoints"]["exports"][name] = {
            "section": "body", "template_op_id": name, "op": op["op"],
            "checkpoints": [{
                "id": f"inkling2.layer6.{name}", "producer": name, "tensor": name,
                "logical_layout": "token_major_contiguous",
                "axis_names": ["token", "head", "channel"], "storage_dtype": "fp32",
            }],
        }
    graph["name"] = "inkling2_mini_layer6_relative_attention_fp32"
    graph["native_entry"]["function"] = "ck_inkling2_mini_layer6_relative_attention_fp32"
    graph["contract"]["runtime_invariants"]["scope"] = (
        "generated K/V projection and static convolution through attention over stored cache; supplied Q, bias and sinks"
    )
    return graph


def selected_expert(tokens=3, width=2304, inner=1152, *, layer=6, expert=7,
                    gate_cap=4.0, up_cap=25.0):
    """Generated FP32 path for one preselected expert with expanded weights."""
    if type(layer) is not int or not 0 <= layer < 24 or type(expert) is not int or not 0 <= expert < 128:
        raise ValueError("invalid checkpoint layer or expert")
    sizes = {"hidden": width, "gate": inner, "up": inner, "activated": inner, "down": width}
    shapes = {name: [tokens, columns] for name, columns in sizes.items()}
    prefix = f"model.llm.layers.{layer}.mlp.experts.expanded.{expert}."
    ops = [_project(name, "external:hidden", width, inner, tokens, name, weight_prefix=prefix)
           for name in ("gate", "up")]
    elements = tokens * inner
    ops.append({
        "id": "activated", "op": "softcapped_swiglu_rows_checked",
        "kernel": "softcapped_swiglu_rows_checked_f32", "returns_status": True,
        "graph_slots": {"inputs": {"gate": "gate", "up": "up"}, "outputs": {"output": "activated"}},
        "params": {"N": elements, "gate_cap": gate_cap, "up_cap": up_cap, "call_constants": {
            "gate_elements": elements, "up_elements": elements, "output_elements": elements,
            "elements": elements,
        }},
    })
    ops.append(_project("down", "activated", inner, width, tokens, "down", weight_prefix=prefix))
    return _graph("selected_expert", tokens, width, shapes, ops, layer=layer,
                  scope="one preselected expert, expanded checkpoint weights, FP32 operands and outputs")


def selected_iq2_xs_nvfp4_expert(tokens=4, width=2304, inner=1152, *, layer=0, expert=0):
    """Generate one split IQ2_XS gate/up and NVFP4 down with external GGUF scales."""
    from version.v8.scripts.convert_gguf_to_bump_v8 import GGML_TYPE_IQ2_XS, GGML_TYPE_NVFP4, ggml_row_bytes

    graph = selected_expert(tokens, width, inner, layer=layer, expert=expert)
    body = graph["block_types"]["block"]["body"]
    shapes, bindings = graph["activation_buffers"], graph["activation_bindings"]
    ops = []
    for node in body["ops"]:
        name = node["id"]
        if name == "activated":
            ops.append(node)
            continue
        cin, cout = (inner, width) if name == "down" else (width, inner)
        if name == "down":
            provider, dtype = "linear_rows_nvfp4_q8_0_checked_f32", GGML_TYPE_NVFP4
            work = (tokens * (cin // 32) * 34 + 3) // 4 + tokens * cout
        else:
            provider, dtype = "linear_rows_iq2_xs_q8_k_checked_f32", GGML_TYPE_IQ2_XS
            work = tokens * (cout + (cin // 256) * 73)
        raw = name + "_raw"
        shapes[raw], bindings[raw] = shapes[name], raw
        node.update(id=raw, op="linear_rows_checked_no_bias", kernel=provider)
        node["graph_slots"]["outputs"] = {"output": raw}
        node["params"] = {"M": tokens, "K": cin, "N": cout, "W": work, "call_constants": {
            "input_elements": tokens * cin, "weight_bytes": cout * ggml_row_bytes(dtype, cin),
            "output_elements": tokens * cout, "rows": tokens, "width": cin, "channels": cout,
            "work_elements": work,
        }}
        ops.append(node)
        gain = "down_scale" if name == "down" else "gate_up_scale"
        shapes[gain], bindings[gain] = {"shape": [1]}, gain
        count = tokens * cout
        ops.append({
            "id": name, "op": "scale_vector_checked", "kernel": "scale_vector_checked_f32",
            "returns_status": True, "graph_slots": {"inputs": {"input": raw, "gain": "external:" + gain},
                                                   "outputs": {"output": name}},
            "params": {"R": count, "X": count, "call_constants": {
                "rows": count, "input_elements": count, "gain_elements": 1,
                "output_elements": count, "scratch_elements": count,
            }},
        })
    body["ops"] = ops
    graph.pop("semantic_checkpoints")
    graph["contract"] = {"runtime_invariants": {"inference_only": True,
                        "scope": "one preselected mixed GGUF expert, packed weights and explicit GGUF scales"}}
    graph["name"] = "inkling_selected_iq2_xs_nvfp4_expert"
    graph["native_entry"]["function"] = "ck_" + graph["name"]
    return graph


def expert_router(tokens=4, width=2304, experts=128, top_k=8, *, layer=6, route_scale=8.0):
    """Checked no-group routing from synthetic or captured post-normalization rows."""
    if type(experts) is not int or type(top_k) is not int or not 1 <= top_k <= experts <= 1024:
        raise ValueError("invalid router dimensions")
    prefix = f"model.llm.layers.{layer}.mlp.gate."
    shapes = {"hidden": [tokens, width], "logits": [tokens, experts],
              "correction_bias": [experts], "indices": [tokens, top_k],
              "route_weights": [tokens, top_k]}
    ops = [_project("logits", "external:hidden", width, experts, tokens, "weight", weight_prefix=prefix)]
    ops.append({
        "id": "indices", "op": "sigmoid_topk_router_checked",
        "kernel": "sigmoid_topk_router_checked_f32", "returns_status": True,
        "graph_slots": {"inputs": {"logits": "logits", "bias": "external:correction_bias"},
                        "outputs": {"indices": "indices", "weights": "route_weights"}},
        "params": {"R": tokens, "E": experts, "K": top_k, "route_scale": route_scale,
                   "call_constants": {
                       "logits_elements": tokens * experts, "bias_elements": experts,
                       "indices_elements": tokens * top_k, "weights_elements": tokens * top_k,
                       "rows": tokens, "experts": experts, "top_k": top_k,
                   }},
    })
    graph = _graph("expert_router", tokens, width, shapes, ops, layer=layer,
                   scope="ungrouped sigmoid router; FP32 projection and scores; no expert dispatch")
    checkpoints = graph["semantic_checkpoints"]["exports"]["indices"]["checkpoints"]
    checkpoints[0].update(id=f"inkling2.layer{layer}.expert_router.weights",
                          tensor="route_weights", axis_names=["token", "route"])
    return graph


def bind_packed_expert_banks(node, gate_storage, down_storage, *, scale_names=None):
    from version.v8.scripts.convert_gguf_to_bump_v8 import (
        GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ4_NL, GGML_TYPE_NVFP4, GGML_TYPE_Q3_K, GGML_TYPE_Q8_0, ggml_row_bytes,
    )

    p = node["params"]
    rows, width, inner, top_k, slots = (p[key] for key in ("R", "H", "I", "K", "S"))
    gate_type = {"IQ2_S": GGML_TYPE_IQ2_S, "IQ2_XS": GGML_TYPE_IQ2_XS,
                 "IQ3_S": GGML_TYPE_IQ3_S, "IQ3_XXS": GGML_TYPE_IQ3_XXS,
                 "NVFP4": GGML_TYPE_NVFP4, "Q3_K": GGML_TYPE_Q3_K}[gate_storage]
    down_type = {"IQ4_NL": GGML_TYPE_IQ4_NL, "NVFP4": GGML_TYPE_NVFP4}[down_storage]
    if (scale_names is not None) != (down_storage == "NVFP4"):
        raise ValueError("packed expert scale bindings disagree with the down provider")
    hidden_bytes = ggml_row_bytes(GGML_TYPE_Q8_0, width) if gate_storage == "NVFP4" else width // 256 * 292
    row_work = 3 * inner + (hidden_bytes + ggml_row_bytes(GGML_TYPE_Q8_0, inner) + 3) // 4
    p["W"] = rows * (top_k + 1) * width + (top_k if rows == 1 else rows) * row_work
    p["call_constants"].update(
        matrix_bytes=slots * inner * ggml_row_bytes(gate_type, width),
        down_matrix_bytes=slots * width * ggml_row_bytes(down_type, inner),
        work_elements=p["W"],
    )
    p["weight_storage"] = {"gate": gate_storage, "up": gate_storage, "down": down_storage}
    node["kernel"] = f"routed_softcapped_experts_checked_{gate_storage.lower()}_{down_storage.lower()}"
    if scale_names is not None:
        gate_up_scales, down_scales = scale_names
        p["call_constants"]["scale_elements"] = slots
        node["weight_refs"].update(gate_up_scales=gate_up_scales, down_scales=down_scales)
        node["kernel"] += "_scaled"
    return node


def routed_expert_mixture(tokens, width, inner, experts, top_k, slots, *,
                          layer=6, storage="f32", route_scale=8.0, gate_cap=4.0, up_cap=25.0,
                          q8_activations=False):
    """Connect generated routing, checked expert dispatch and weighted mixture."""
    if (type(slots) is not int or not 1 <= slots <= experts
            or storage not in {"f32", "q8_0", "iq4_nl"}
            or storage != "f32" and (width % 32 or inner % 32)):
        raise ValueError("unsupported routed expert bank")
    if q8_activations and storage != "q8_0":
        raise ValueError("Q8_0 activation is only available with Q8_0 expert weights")
    graph = expert_router(tokens, width, experts, top_k, layer=layer, route_scale=route_scale)
    graph["name"] = f"inkling2_mini_layer{layer}_routed_experts_{storage}"
    graph["native_entry"]["function"] = "ck_" + graph["name"]
    graph["contract"]["runtime_invariants"].update(
        inner=inner, scope="checked routed MoE with caller-provided expert bank"
    )
    graph["activation_buffers"].update(
        expert_slots={"shape": [experts]},
        expert_output={"shape": [tokens * top_k, width]},
        mixture={"shape": [tokens, width]},
    )
    graph["activation_bindings"].update({p: p for p in ("expert_slots", "expert_output", "mixture")})
    row_work = 3 * inner
    staged = tokens * (top_k + 1) * width
    if q8_activations:
        row_work += ((width + inner) // 32 * 34 + 3) // 4
    work = staged + row_work * (tokens if q8_activations else 1)
    elements = slots * inner * width
    block_bytes = {"q8_0": 34, "iq4_nl": 18}
    prefix = f"model.llm.layers.{layer}.mlp.experts.bank."
    mixture = {
        "id": "mixture", "op": "routed_softcapped_experts_checked",
        "kernel": f"routed_softcapped_experts_checked_{storage}" + ("_q8_activation" if q8_activations else ""),
        "returns_status": True,
        "graph_slots": {
            "inputs": {"hidden": "external:hidden", "ids": "indices",
                       "route_weights": "route_weights", "expert_slots": "external:expert_slots"},
            "outputs": {"expert_output": "expert_output", "output": "mixture"},
        },
        "weight_refs": {port: prefix + port for port in ("gate", "up", "down")},
        "params": {
            "R": tokens, "H": width, "I": inner, "E": experts, "S": slots, "K": top_k,
            "P": tokens * top_k, "W": work, "gate_cap": gate_cap, "up_cap": up_cap,
            "call_constants": {
                "rows": tokens, "hidden_dim": width, "inner": inner, "experts": experts,
                "slots": slots, "top_k": top_k,
                "matrix_bytes": 4 * elements if storage == "f32" else elements // 32 * block_bytes[storage],
                "hidden_elements": tokens * width, "id_elements": tokens * top_k,
                "route_elements": tokens * top_k, "expert_slot_elements": experts,
                "expert_output_elements": tokens * top_k * width,
                "output_capacity": tokens * width, "work_elements": work,
            },
        },
    }
    graph["block_types"]["block"]["body"]["ops"].append(mixture)
    graph["semantic_checkpoints"]["exports"]["mixture"] = {
        "section": "body", "template_op_id": "mixture", "op": mixture["op"],
        "checkpoints": [
            {"id": f"inkling2.layer{layer}.routed_experts.{name}", "producer": "mixture",
             "tensor": name, "logical_layout": "token_major_contiguous",
             "axis_names": [axis, "channel"], "storage_dtype": "fp32"}
            for name, axis in (("expert_output", "route"), ("mixture", "token"))
        ],
    }
    return graph


def sliding_attention_replay(prefill_tokens=8, width=2304, kv_width=1024, taps=4,
                             slots=(6, 24, 36), kv_heads=8, query_heads=24,
                             relative_dim=16, band=1024, window=1024, q_clip=22.627416997969522,
                             rel_clip=8.0, *, cache_capacity=None):
    """Connect the layer-6 sliding attention path from Q/K/V inputs to gated output."""
    graph = relative_attention_replay(prefill_tokens, width, kv_width, taps, slots, kv_heads,
                                      query_heads, band, window, cache_capacity=cache_capacity)
    template = graph["block_types"]["block"]["body"]
    outputs, schedule = {}, []
    dim = kv_width // kv_heads
    query_width = query_heads * dim
    rel_width = query_heads * relative_dim
    shapes = graph["activation_buffers"]

    def buffer(name, shape):
        shapes[name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        return name

    def clip(name, source, head_dim, tokens, limit, weight):
        channels = query_heads * head_dim
        return {
            "id": name, "op": "scaled_head_l2_clip_checked",
            "kernel": "scaled_head_l2_clip_checked_f32", "returns_status": True,
            "weight_refs": {"gamma": LAYER + weight},
            "graph_slots": {"inputs": {"input": source}, "outputs": {"output": name}},
            "params": {"R": tokens, "C": channels, "H": query_heads, "D": head_dim,
                       "cap": limit, "epsilon": 1e-6, "call_constants": {
                "rows": tokens, "channels": channels, "heads": query_heads, "dim": head_dim,
                "input_elements": tokens * channels, "output_elements": tokens * channels,
                "gamma_elements": channels,
            }},
        }

    for op in template["ops"]:
        if op["op"] != "gqa_relative_sink_checked":
            schedule.append(op)
            continue
        attention = op["id"]
        entry = attention.removesuffix("_attention")
        tokens = op["params"]["T"]
        source = "external:" + buffer(entry + "_query_input", [tokens, width])
        q, rel, sink = (entry + "_" + port for port in ("query", "relative_band", "sink"))
        q_raw = buffer(entry + "_query_raw", [tokens, query_width])
        rel_raw = buffer(entry + "_relative_raw", [tokens, rel_width])
        rel_scaled = buffer(entry + "_relative_scaled", [tokens * query_heads, relative_dim])
        gate = buffer(entry + "_gate", [tokens, query_width])
        gated = buffer(entry + "_gated_attention", [tokens, query_width])
        result = buffer(entry + "_projected_attention", [tokens, width])
        schedule.extend((
            _project(q_raw, source, width, query_width, tokens, "attn.wq_du.weight"),
            clip(q, q_raw, dim, tokens, q_clip, "attn.q_l2_clip.scale"),
            _project(rel_raw, source, width, rel_width, tokens, "attn.wr_du.weight"),
            clip(rel_scaled, rel_raw, relative_dim, tokens, rel_clip, "attn.rel_l2_clip.scale"),
            _project(rel, rel_scaled, relative_dim, band, tokens * query_heads, "attn.rel_logits_proj.proj"),
            _project(sink, source, width, query_heads, tokens, "attn.attn_sink_proj.weight"),
        ))
        for port, name in (("query", q), ("relative", rel), ("sink", sink)):
            op["graph_slots"]["inputs"][port] = name
        count = tokens * query_width
        schedule.extend((
            op,
            _project(gate, source, width, query_width, tokens, "attn.gate_attn.weight"),
            {
                "id": gated, "op": "sigmoid_gate_rows_checked",
                "kernel": "sigmoid_gate_rows_checked_f32", "returns_status": True,
                "graph_slots": {"inputs": {"input": attention, "gate": gate}, "outputs": {"output": gated}},
                "params": {"N": count, "call_constants": {
                    "input_elements": count, "gate_elements": count,
                    "output_elements": count, "elements": count,
                }},
            },
            _project(result, gated, query_width, width, tokens, "attn.wo_ud.weight"),
        ))
        outputs[attention] = result
        boundary = schedule[-1]
        graph["semantic_checkpoints"]["exports"][result] = {
            "section": "body", "template_op_id": result, "op": boundary["op"],
            "checkpoints": [{
                "id": f"inkling2.layer6.{result}", "producer": result, "tensor": result,
                "logical_layout": "token_major_contiguous", "axis_names": ["token", "channel"],
                "storage_dtype": "fp32",
            }],
        }
    for segment in graph["native_entry"]["segments"]:
        segment["last_op"] = outputs[segment["last_op"]]
    template["ops"] = schedule
    graph["name"] = "inkling2_mini_layer6_sliding_attention_fp32"
    graph["native_entry"]["function"] = "ck_" + graph["name"]
    graph["contract"]["runtime_invariants"]["scope"] = (
        "layer-6 sliding attention from supplied normalized Q/K/V rows through gated output"
    )
    return graph

def vision_patch(tokens=4, patch=20, width=1024):
    """Flattened RGB patches in merger order, before position and class embeddings."""
    channels = 3 * patch**2
    op = _project("embedded", "external:pixels", channels, width, tokens,
                  "backbone.embeddings.patch_embedding.weight", weight_prefix="model.visual.")
    return _graph("patch", tokens, channels,
                  {"pixels": [tokens, channels], "embedded": [tokens, width]}, [op],
                  layer="vision", scope="RGB patch projection only")


def vision_merger(tokens=1, width=1024, merge=2, inner=4096, hidden=2304):
    """One row per group of spatially adjacent vision states, class tokens removed."""
    channels = merge**2 * width
    count = tokens * inner
    ops = [
        _project("projected", "external:features", channels, inner, tokens,
                 "proj_in.weight", weight_prefix="model.visual."),
        {"id": "activated", "op": "gelu", "kernel": "gelu_rows_erf_checked_f32",
         "returns_status": True,
         "graph_slots": {"inputs": {"input": "projected"}, "outputs": {"output": "activated"}},
         "params": {"M": tokens, "C": inner, "Q": count, "call_constants": {
             "gelu_input_elements": count, "gelu_input_stride": inner,
             "gelu_output_elements": count, "gelu_output_stride": inner,
             "gelu_scratch_elements": count, "gelu_rows": tokens, "gelu_channels": inner}}},
        _project("text_rows", "activated", inner, hidden, tokens,
                 "proj_out.weight", weight_prefix="model.visual."),
    ]
    return _graph("merger", tokens, channels, {"features": [tokens, channels],
                  "projected": [tokens, inner], "activated": [tokens, inner],
                  "text_rows": [tokens, hidden]}, ops, layer="vision",
                  scope="supplied grouped vision features through the image-to-text projector")


def draft_projections(tokens=8, width=2304, query=3072, kv=1024, rank=256):
    """Separate draft and context streams plus the two Markov projections."""
    shapes, ops = {}, []
    for name, source, channels in (
        ("q_proj", "draft", query), ("k_proj", "draft", kv), ("v_proj", "draft", kv),
        ("k_proj_ctx", "context", kv), ("v_proj_ctx", "context", kv),
    ):
        shapes[source] = [tokens, width]
        shapes[name] = [tokens, channels]
        ops.append(_project(name, "external:" + source, width, channels, tokens,
                            name + ".weight", weight_prefix="layers.0.self_attn."))
    for name, source, n, out in (("rnn_proj", "joined", 2 * (width + rank), 3 * rank),
                                 ("hidden_out", "state", rank, width)):
        shapes[source] = [tokens, n]
        shapes[name] = [tokens, out]
        ops.append(linear(name, "external:" + source, name, n, out, tokens, "markov_head." + name))
    return _graph("projections", tokens, width, shapes, ops, layer="draft",
                  scope="isolated draft attention and Markov linear maps on supplied rows")
