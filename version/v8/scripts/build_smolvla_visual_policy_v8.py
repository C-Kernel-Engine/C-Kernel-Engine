"""Declare the SmolVLA pixel, text and state ingress into the generated policy."""

from version.v8.scripts.build_smolvla_action_expert_v8 import BACKBONE, build_circuit as expert
from version.v8.scripts.checked_circuit_authoring_v8 import linear

MODEL = "model.vlm_with_expert.vlm.model"
ACTION_AFFINE = "policy.action_unnormalizer"


def pack_action_unnormalizer(mean, std, model_width=32):
    """Pack the publisher's inverse mean/std transform for checked linear rows."""
    import numpy as np

    mean, std = np.asarray(mean, dtype=np.float32), np.asarray(std, dtype=np.float32)
    if mean.ndim != 1 or mean.shape != std.shape or not 1 <= mean.size <= model_width:
        raise ValueError("invalid action statistics shape")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std < 0):
        raise ValueError("invalid action mean or standard deviation")
    matrix = np.zeros((mean.size, model_width), dtype=np.float32)
    np.fill_diagonal(matrix, std)
    return {ACTION_AFFINE + ".weight": matrix, ACTION_AFFINE + ".bias": mean.copy()}


def build_circuit(cameras=2, language_rows=48, *, action_channels=None):
    if type(cameras) is not int or not 1 <= cameras <= 3 or type(language_rows) is not int or not 1 <= language_rows <= 48:
        raise ValueError("invalid SmolVLA camera or language count")
    memory = cameras * 64 + language_rows + 1
    graph, config, weights = expert(memory, prefix_width=960)
    shapes = graph["activation_buffers"]
    types = config["activation_buffer_dtypes"]
    ops = []

    def buffer(name, shape, dtype="fp32"):
        shapes[name] = {"shape": shape}
        types[name] = dtype

    def emit(name, shape, kind, kernel, inputs, dims, constants, refs=None):
        buffer(name, shape)
        op = {
            "id": name, "op": kind, "kernel": kernel, "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": {"output": name}},
            "params": {**dims, "call_constants": constants},
        }
        if refs:
            op["weight_refs"] = refs
        ops.append(op)

    def lookup(name, ids, rows, table, entries, channels):
        weights[table] = ([entries, channels], "F32")
        emit(name, [rows, channels], "embedding_lookup_token_major_checked",
             "audio_text_embedding_token_major_f32", {"ids": "external:" + ids},
             {"T": rows, "V": entries, "C": channels},
             {"id_elements": rows, "table_elements": entries * channels, "vocabulary": entries,
              "channels": channels, "table_stride": channels, "output_elements": rows * channels,
              "tokens": rows, "output_stride": channels}, {"table": table})

    def project(name, source, rows, columns, channels, prefix, bias=True):
        buffer(name, [rows, channels])
        op = linear(name, source, name, columns, channels, rows, prefix)
        weights[prefix + ".weight"] = ([channels, columns], "F32")
        if bias:
            weights[prefix + ".bias"] = ([channels], "F32")
        else:
            op.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32")
            del op["weight_refs"]["bias"], op["params"]["call_constants"]["linear_bias_elements"]
        ops.append(op)

    def windows(name, source, side, tile, channels):
        rows, width = (side // tile) ** 2, tile * tile * channels
        elements = side * side * channels
        provider = "spatial_window_layout_f32_checked"
        emit(name, [rows, width], provider, provider, {"input": source},
             {"IR": side * side, "IC": channels, "OR": rows, "OC": width},
             {"input_elements": elements, "output_elements": elements, "height": side, "width": side,
              "window_h": tile, "window_w": tile, "heads": 1, "channels": channels, "unpack": 0})

    def add(name, left, right, rows=1024, channels=768):
        count = rows * channels
        emit(name, [rows, channels], "add_rows_checked", "add_rows_checked_f32", {"left": left, "right": right},
             {"N": count}, dict.fromkeys(("left_elements", "right_elements", "output_elements", "elements"), count))

    def norm(name, source, prefix):
        weights[prefix + ".weight"] = ([768], "F32")
        weights[prefix + ".bias"] = ([768], "F32")
        emit(name, [1024, 768], "layernorm_rows_param_checked", "layernorm_rows_checked_param_epsilon_f32",
             {"input": source}, {"M": 1024, "C": 768, "Q": 1024 * 770, "epsilon": 1e-6},
             {"norm_input_elements": 1024 * 768, "norm_input_stride": 768, "norm_gamma_elements": 768,
              "norm_beta_elements": 768, "norm_output_elements": 1024 * 768, "norm_output_stride": 768,
              "norm_scratch_elements": 1024 * 770, "norm_rows": 1024, "norm_channels": 768},
             {"gamma": prefix + ".weight", "beta": prefix + ".bias"})

    def scale(name, source, rows):
        count = rows * 960
        emit(name, [rows, 960], "scale_vector_checked", "scale_vector_checked_f32",
             {"input": source, "gain": "external:embedding_gain"}, {"R": count, "X": count},
             {"input_elements": count, "gain_elements": 1, "output_elements": count,
              "scratch_elements": count, "rows": count})

    def append(name, first, first_rows, second, second_rows):
        a, b = first_rows * 960, second_rows * 960
        emit(name, [first_rows + second_rows, 960], "concat_feature_rows_checked", "concat_feature_rows_checked_f32",
             {"left": first, "right": second}, {"R": 1, "L": a, "C": b, "J": a + b},
             {"left_elements": a, "right_elements": b, "output_elements": a + b,
              "rows": 1, "left_width": a, "right_width": b, "width": a + b})

    vision = MODEL + ".vision_model"
    buffer("vision.position_ids", [1024], "i32")
    buffer("embedding_gain", [1])
    lookup("vision.position", "vision.position_ids", 1024, vision + ".embeddings.position_embedding.weight", 1024, 768)
    previous = None
    for camera in range(cameras):
        scope = f"camera_{camera}."
        buffer(scope + "pixels", [512 * 512, 3])
        windows(scope + "patches", "external:" + scope + "pixels", 512, 16, 3)
        project(scope + "projected", scope + "patches", 1024, 768, 768, vision + ".embeddings.patch_embedding")
        x = scope + "positioned"
        add(x, scope + "projected", "vision.position")
        for layer in range(12):
            stem = scope + f"layer_{layer}."
            prefix = vision + f".encoder.layers.{layer}."
            norm(stem + "norm1", x, prefix + "layer_norm1")
            for port in "qkv":
                project(stem + port, stem + "norm1", 1024, 768, 768, prefix + "self_attn." + port + "_proj")
            emit(stem + "context", [1024, 768], "attention_full_token_major_checked",
                 "attention_full_token_major_f32_checked",
                 {role: stem + port for role, port in zip(("query", "key", "value"), "qkv", strict=True)},
                 {"T": 1024, "H": 12, "D": 64},
                 {**dict.fromkeys(("attention_query_elements", "attention_key_elements", "attention_value_elements",
                                   "attention_output_elements"), 1024 * 768),
                  "attention_tokens": 1024, "attention_heads": 12, "attention_head_dim": 64})
            project(stem + "out", stem + "context", 1024, 768, 768, prefix + "self_attn.out_proj")
            add(stem + "residual", x, stem + "out")
            norm(stem + "norm2", stem + "residual", prefix + "layer_norm2")
            project(stem + "up", stem + "norm2", 1024, 768, 3072, prefix + "mlp.fc1")
            emit(stem + "activated", [1024, 3072], "gelu", "gelu_rows_tanh_checked_f32",
                 {"input": stem + "up"}, {"M": 1024, "C": 3072, "Q": 1024 * 3072},
                 {"gelu_input_elements": 1024 * 3072, "gelu_input_stride": 3072,
                  "gelu_output_elements": 1024 * 3072, "gelu_output_stride": 3072,
                  "gelu_scratch_elements": 1024 * 3072, "gelu_rows": 1024, "gelu_channels": 3072})
            project(stem + "down", stem + "activated", 1024, 3072, 768, prefix + "mlp.fc2")
            x = stem + "output"
            add(x, stem + "residual", stem + "down")
        norm(scope + "norm", x, vision + ".post_layernorm")
        windows(scope + "tiles", scope + "norm", 32, 4, 768)
        project(scope + "tokens", scope + "tiles", 64, 12288, 960, MODEL + ".connector.modality_projection.proj", False)
        scale(scope + "scaled", scope + "tokens", 64)
        if previous is None:
            previous = scope + "scaled"
        else:
            append(scope + "image_prefix", previous, camera * 64, scope + "scaled", 64)
            previous = scope + "image_prefix"

    buffer("language_ids", [language_rows], "i32")
    lookup("text_embedding", "language_ids", language_rows, BACKBONE + ".embed_tokens.weight", 49280, 960)
    scale("scaled_text", "text_embedding", language_rows)
    append("vision_text", previous, cameras * 64, "scaled_text", language_rows)
    buffer("state", [1, 32])
    project("state_embedding", "external:state", 1, 32, 960, "model.state_proj")
    append("prefix_embedding", "vision_text", memory - 1, "state_embedding", 1)
    body = graph["block_types"]["block"]["body"]
    for op in body["ops"]:
        inputs = op["graph_slots"]["inputs"]
        for port, name in inputs.items():
            if name == "external:prefix_embedding":
                inputs[port] = "prefix_embedding"
    body["ops"][:0] = ops
    if action_channels is not None:
        normalized = body["ops"][-1]["graph_slots"]["outputs"]["output"]
        action_rows, model_width = shapes[normalized]["shape"]
        if type(action_channels) is not int or not 1 <= action_channels <= model_width:
            raise ValueError("invalid action output channel count")
        buffer("action_output", [action_rows, action_channels])
        weights[ACTION_AFFINE + ".weight"] = ([action_channels, model_width], "F32")
        weights[ACTION_AFFINE + ".bias"] = ([action_channels], "F32")
        body["ops"].append(
            linear("action_output", normalized, "action_output", model_width, action_channels, action_rows,
                   ACTION_AFFINE)
        )
    graph["activation_bindings"] = {name: name for name in shapes}
    graph["name"] = "smolvla_visual_policy"
    graph["native_entry"]["function"] = "ck_smolvla_visual_policy"
    config.update(context_length=1024, max_seq_len=1024)
    return graph, config, weights
