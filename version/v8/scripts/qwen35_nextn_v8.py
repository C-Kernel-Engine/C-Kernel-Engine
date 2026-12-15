"""Qwen NextN ingress using the existing checked compiler and packed projection."""

import math
from version.v8.scripts.checked_circuit_authoring_v8 import Graph


def nextn_ingress(rows, width, epsilon):
    """Consume selected token embeddings and post-final-norm target hidden states."""
    if type(rows) is not int or rows < 1 or type(width) is not int or width < 1 or width % 16:
        raise ValueError("Q8_0 needs positive rows and a joined width divisible by 32")
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("invalid normalization epsilon")
    g = Graph("qwen35_nextn_ingress", rows, width, 1, 2 * width)
    del g.buffers["input"]
    elements = rows * width
    for source, role in (("embedding", "enorm"), ("hidden", "hnorm")):
        g.buffers[source] = {"shape": [rows, width]}
        g.op(
            role,
            "rmsnorm_rows_checked",
            "rmsnorm_rows_checked_f32",
            {"input": "external:" + source},
            width,
            {
                "input_elements": elements,
                "input_stride": width,
                "gamma_elements": width,
                "output_elements": elements,
                "output_stride": width,
                "rows": rows,
                "width": width,
            },
            refs={"gamma": g.weight("nextn." + role, width)},
            R=rows,
            C=width,
            eps=epsilon,
        )
    g.op(
        "joined",
        "concat_feature_rows_checked",
        "concat_feature_rows_checked_f32",
        {"left": "enorm", "right": "hnorm"},
        2 * width,
        {
            "left_elements": elements,
            "right_elements": elements,
            "output_elements": 2 * elements,
            "rows": rows,
            "left_width": width,
            "right_width": width,
            "width": 2 * width,
        },
        R=rows,
        L=width,
        C=width,
        J=2 * width,
    )
    g.weights["nextn.eh_proj"] = ([width, 2 * width], "Q8_0")
    g.op(
        "projected",
        "linear_rows_q8_0_checked",
        "linear_rows_q8_0_checked_f32",
        {"input": "joined"},
        width,
        {
            "rows": rows,
            "width": 2 * width,
            "channels": width,
            "input_elements": 2 * elements,
            "output_elements": elements,
            "weight_bytes": 2 * width // 32 * 34 * width,
        },
        refs={"weight": "nextn.eh_proj"},
        M=rows,
        K=2 * width,
        N=width,
    )
    return g.finish()


def load_ingress(source, rows):
    """Derive offsets from the open GGUF itself. Never trust a detached manifest."""
    from version.v8.scripts.convert_gguf_to_bump_v8 import (
        GGUFError,
        GGUFReader,
        qwen35_mtp_manifest,
        read_gguf_directory,
        validate_gguf_payload,
    )

    reader = GGUFReader(source)
    if reader._read_exact(4) != b"GGUF" or reader.u32() != 3:
        raise GGUFError("NextN requires GGUF v3")
    count, fields = reader.u64(), reader.u64()
    wanted = {"general.architecture", "general.alignment", "split.count"}
    for arch in ("qwen35", "qwen35moe"):
        wanted.update(
            arch + "." + key
            for key in (
                "block_count",
                "nextn_predict_layers",
                "embedding_length",
                "feed_forward_length",
                "attention.head_count",
                "attention.head_count_kv",
                "attention.key_length",
                "attention.value_length",
                "attention.layer_norm_rms_epsilon",
                "expert_count",
                "expert_used_count",
                "expert_feed_forward_length",
                "expert_shared_feed_forward_length",
            )
        )
    meta, tensors, start = read_gguf_directory(reader, fields, count, wanted)
    validate_gguf_payload(
        tensors, start, meta.get("general.alignment", 32), reader.file_size(), require_known_sizes=True
    )
    mapping = qwen35_mtp_manifest(meta, tensors, start)
    if mapping["status"] != "mapped":
        raise GGUFError("checkpoint has no NextN block")
    arch = meta["general.architecture"]
    width = meta[arch + ".embedding_length"]
    epsilon = meta.get(arch + ".attention.layer_norm_rms_epsilon")
    graph = nextn_ingress(rows, width, epsilon)
    weights = {}
    for key, (_, storage) in graph.weights.items():
        info = mapping["tensors"][key]
        if info["dtype"] != storage:
            raise GGUFError(f"{key}: expected {storage}, got {info['dtype']}")
        source.seek(info["offset"])
        raw = source.read(info["bytes"])
        if len(raw) != info["bytes"]:
            raise GGUFError(f"short read for {key}")
        weights[key] = raw
    return graph, weights, mapping, epsilon
