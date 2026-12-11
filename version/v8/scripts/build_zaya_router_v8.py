"""Author ZAYA's router with explicit BF16 boundaries and inter-layer state."""

from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_row_norm
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


STEM = "mlp.gate."
TOP1 = "softmax_top1_router_bf16_checked"


def router_selection(rows, classes, skip_last, source, bias):
    return {
        "id": "select_expert", "op": TOP1, "kernel": TOP1, "returns_status": True,
        "graph_slots": {"inputs": {"logits": source}, "outputs": {"expert": "expert", "route": "route"}},
        "weight_refs": {"bias": bias},
        "params": {"T": rows, "C": classes, "call_constants": {
            "rows": rows, "classes": classes, "logits_elements": rows * classes, "skip_last": int(skip_last),
        }},
    }


def build_router(rows, *, width=2048, router_width=256, experts=16, use_prior_state=False,
                 expert_inner=None, epsilon=1e-5, packed=False, reference_arithmetic=False):
    if any(type(n) is not int or n < 1 for n in (rows, width, router_width, experts)):
        raise ValueError("invalid router geometry")
    if expert_inner is not None and (type(expert_inner) is not int or expert_inner < 1):
        raise ValueError("invalid expert width")
    if packed and (expert_inner is None or width % 16 or expert_inner % 8):
        raise ValueError("packed experts require complete projection tiles")
    if reference_arithmetic and (not packed or router_width % 16):
        raise ValueError("reference arithmetic requires packed router tiles")
    classes = experts + 1
    graph = projection_graph(rows, width, classes)
    graph["name"] = "zaya_router"
    graph["native_entry"]["function"] = "ck_zaya_router"
    buffers = {}
    dtypes = {}
    weights = {}
    ops = []

    def register(name, channels, dtype="bf16"):
        buffers[name] = {"shape": [rows, channels]}
        dtypes[name] = dtype
        return name

    def emit(name, provider, inputs, output, constants, *, refs=None, operation=None, **symbols):
        ops.append({
            "id": name, "op": operation or provider, "kernel": provider, "returns_status": True, "weight_refs": refs or {},
            "graph_slots": {"inputs": inputs, "outputs": output},
            "params": {**symbols, "call_constants": constants},
        })

    def project(name, source, incoming, outgoing, key, *, bias=True):
        stem = STEM + key
        projection = projection_graph(rows, incoming, outgoing)["block_types"]["block"]["body"]["ops"][0]
        refs = {"weight": stem + ".weight"}
        weights[refs["weight"]] = ([outgoing, incoming], "BF16")
        if bias:
            projection.update(op="linear_rows_bias_bf16_checked", kernel="linear_rows_bias_bf16_checked")
            projection["params"]["call_constants"]["bias_elements"] = outgoing
            refs["bias"] = stem + ".bias"
            weights[refs["bias"]] = ([outgoing], "BF16")
            if reference_arithmetic and key in ("down_proj", "router_mlp.fc2"):
                projection["kernel"] = "linear_rows_bias_bf16_packed_checked"
                projection["params"]["call_constants"]["pair_chunk"] = min(incoming // 2, 256 if rows == 1 else 512)
        projection.update(
            id=name, weight_refs=refs,
            graph_slots={"inputs": {"input": source}, "outputs": {"output": register(name, outgoing)}},
        )
        ops.append(projection)

    def gelu(name, source):
        widened, activated = name + "_widened", name + "_fp32"
        emit(widened, "cast_bf16_f32_checked", {"input": source}, {"output": register(widened, router_width, "fp32")},
             {"count": elements}, N=elements)
        gelu_provider = ("gelu_rows_erf_piecewise_checked_f32" if reference_arithmetic
                         else "gelu_rows_erf_checked_f32")
        emit(activated, gelu_provider, {"input": widened},
             {"output": register(activated, router_width, "fp32")},
             {"gelu_input_elements": elements, "gelu_input_stride": router_width,
              "gelu_output_elements": elements, "gelu_output_stride": router_width,
              "gelu_scratch_elements": elements, "gelu_rows": rows, "gelu_channels": router_width},
             operation="gelu", M=rows, C=router_width, Q=elements)
        emit(name, "cast_f32_bf16_checked", {"input": activated}, {"output": register(name, router_width)},
             {"count": elements}, N=elements)

    elements = rows * router_width
    register("input", width)
    if use_prior_state:
        project("projected_state", "external:input", width, router_width, "down_proj")
        register("prior_state", router_width)
        scale = STEM + "router_states_scale"
        weights[scale] = ([router_width], "BF16")
        emit("scaled_state", "scale_rows_bf16_checked", {"input": "external:prior_state"},
             {"out": register("scaled_state", router_width)}, {"elements": elements, "gain_elements": router_width},
             refs={"weight": scale}, N=elements, D=router_width)
        emit("router_state", "add_bf16_checked", {"left": "projected_state", "right": "scaled_state"},
             {"out": register("router_state", router_width)}, {"elements": elements}, N=elements)
    else:
        project("router_state", "external:input", width, router_width, "down_proj")
    gamma = STEM + "router_mlp.norm.weight"
    weights[gamma] = ([router_width], "BF16")
    ops.append(bf16_row_norm("normalize_state", "router_state", register("normalized", router_width),
                             rows, router_width, epsilon, "rmsnorm_rows_bf16_checked", gamma))
    project("fc1", "normalized", router_width, router_width, "router_mlp.fc1")
    gelu("gelu1", "fc1")
    project("fc2", "gelu1", router_width, router_width, "router_mlp.fc2")
    gelu("gelu2", "fc2")
    project("logits", "gelu2", router_width, classes, "router_mlp.out_proj", bias=False)
    bias = STEM + "balancing_biases"
    weights[bias] = ([classes], "F32")
    register("expert", 1, "i32")
    register("route", 1, "fp32")
    ops.append(router_selection(rows, classes, True, "logits", bias))
    if expert_inner is not None:
        gate_up, down = "mlp.experts.gate_up_proj", "mlp.experts.down_proj"
        weights[gate_up] = ([experts, 2 * expert_inner, width], "BF16")
        weights[down] = ([experts, width, expert_inner], "BF16")
        buffers["expert_rows"] = {"shape": [rows, 1, width]}
        dtypes["expert_rows"] = "bf16"
        emit("expert_output", "routed_swiglu_fp32_route_sum_bf16_checked",
             {"input": "external:input", "ids": "expert", "scores": "route"},
             {"out": register("expert_output", width), "routes": "expert_rows"},
             {"rows": rows, "experts": experts, "top_k": 1, "width": width, "inner": expert_inner,
              "hidden_elements": rows * width, "selected_elements": rows,
              "route_elements": rows * width, "gate_elements": experts * 2 * expert_inner * width,
              "down_elements": experts * width * expert_inner},
             refs={"gate_up": gate_up, "down": down}, R=rows, E=experts, K=1, H=width, I=expert_inner)
        if packed:
            ops[-1]["kernel"] = "routed_swiglu_packed_bf16_checked"
            pairs = min(width, expert_inner) // 2
            ops[-1]["params"]["call_constants"].update(
                single_row_pairs=min(256, pairs), multi_row_pairs=min(512, pairs),
            )
    graph["block_types"]["block"]["body"]["ops"] = ops
    graph["activation_buffers"] = buffers
    graph["activation_bindings"] = {name: name for name in buffers}
    config = {"num_layers": 1, "embed_dim": width, "intermediate_size": router_width,
              "num_heads": 1, "num_kv_heads": 1, "head_dim": width, "context_length": rows,
              "max_seq_len": rows, "activation_buffer_dtypes": dtypes}
    return graph, config, weights
