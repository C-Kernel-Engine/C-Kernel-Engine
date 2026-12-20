"""Connect fixed-pass backbone, evidence pool, and joint option scores in one native entry."""

from copy import deepcopy

from version.v8.decision.build_inkling_decision_bf16_backbone import build_circuit as backbone
from version.v8.decision.build_inkling_decision_joint_head import build_circuit as joint_head
from version.v8.scripts.checked_circuit_authoring_v8 import linear


def build_circuit(rows, options, context, model, *, passes, scratchpad_inner=2048, head_width=512,
                  head_heads=8, evidence_width=256):
    if type(options) is not int or type(context) is not int or not 1 <= options < rows or not 1 <= context <= 64:
        raise ValueError("invalid fixed decision geometry")
    graph, config, weights = backbone(rows, model, passes=passes, scratchpad_inner=scratchpad_inner)
    width = model["hidden_size"]
    features = graph["contract"]["runtime_invariants"]["hidden_output"]
    head, head_config, head_weights = joint_head(options, context, channels=width, width=head_width, heads=head_heads)
    ops = graph["block_types"]["block"]["body"]["ops"]

    def buffer(name, shape, dtype="fp32"):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype
        return name

    def append(name, kind, inputs, shape, dims, constants, *, refs=None, provider=None, scalars=None):
        buffer(name, shape)
        node = {"id": name, "op": kind, "kernel": provider or kind + "_f32", "returns_status": True,
                "graph_slots": {"inputs": inputs, "outputs": {"output": name}},
                "params": dims | (scalars or {}) | {"call_constants": constants}}
        if refs:
            node["weight_refs"] = refs
        ops.append(node)
        return name

    def pool(name, spans, count):
        buffer(spans, [count, 2], "i32")
        return append(name, "token_span_mean_checked", {"input": features, "spans": "external:" + spans},
                      [count, width], {"T": rows, "S": count, "C": width},
                      {"input_elements": rows * width, "input_stride": width, "token_capacity": rows,
                       "valid_tokens": rows, "channels": width, "span_elements": 2 * count,
                       "span_count": count, "output_elements": count * width, "output_stride": width})

    query = pool("decision_features", "decision_spans", options + 1)
    pooled = pool("evidence_pool", "evidence_spans", context)
    size = context * width
    gamma = "evidence.norm.weight"
    weights[gamma] = ([width], "F32")
    normed = append("evidence_norm", "rmsnorm_rows_checked", {"input": pooled}, [context, width],
                    {"R": context, "C": width},
                    {"input_elements": size, "input_stride": width, "gamma_elements": width,
                     "output_elements": size, "output_stride": width, "rows": context, "width": width},
                    refs={"gamma": gamma}, scalars={"eps": 2.0 ** -23})

    def project(name, source, inp, out, weight):
        buffer(name, [context, out])
        node = linear(name, source, name, inp, out, context, "unused")
        node.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32",
                    weight_refs={"weight": weight})
        del node["params"]["call_constants"]["linear_bias_elements"]
        weights[weight] = ([out, inp], "F32")
        ops.append(node)
        return name

    hidden = project("evidence_up", normed, width, evidence_width, "evidence.linear_up.weight")
    size_inner = context * evidence_width
    active = append("evidence_silu", "silu_strided_checked", {"input": hidden}, [context, evidence_width],
                    {"R": context, "C": evidence_width},
                    {"silu_input_elements": size_inner, "silu_input_stride": evidence_width,
                     "silu_output_elements": size_inner, "silu_output_stride": evidence_width,
                     "silu_rows": context, "silu_columns": evidence_width}, provider="silu_strided_f32_checked")
    delta = project("evidence_down", active, evidence_width, width, "evidence.linear_down.weight")
    evidence = append("evidence_features", "add_rows_checked", {"left": pooled, "right": delta},
                      [context, width], {"N": size}, {"left_elements": size, "right_elements": size,
                                                      "output_elements": size, "elements": size})
    names = {"decision_and_options": query, "evidence_rows": evidence}
    for name, spec in head["activation_buffers"].items():
        if name not in names:
            dtype = head_config["activation_buffer_dtypes"].get(name, "fp32")
            names[name] = buffer("joint." + name, spec["shape"], dtype)
    weights.update({"joint." + name: spec for name, spec in head_weights.items()})

    for original in head["block_types"]["head"]["body"]["ops"]:
        node = deepcopy(original)
        node["id"] = "joint." + node["id"]
        for ports in node["graph_slots"].values():
            for role, binding in ports.items():
                name = binding.removeprefix("external:")
                ports[role] = names[name] if name in ("decision_and_options", "evidence_rows") else (
                    ("external:" if binding.startswith("external:") else "") + names[name])
        if "weight_refs" in node:
            node["weight_refs"] = {role: "joint." + name for role, name in node["weight_refs"].items()}
        ops.append(node)
    graph["name"] = "inkling_decision_bf16_request"
    graph["native_entry"]["function"] = "ck_inkling_decision_bf16_request"
    return graph, config, weights
