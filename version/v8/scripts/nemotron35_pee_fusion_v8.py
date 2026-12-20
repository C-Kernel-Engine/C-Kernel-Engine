"""Generate PEE speaker fusion and SALM projection from frame-major operands."""

import math

import numpy as np

from version.v8.scripts.checked_circuit_authoring_v8 import Graph, linear
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_F16, GGML_TYPE_F32, GGUFError, GGUFReader, read_gguf_directory, validate_gguf_payload,
)


def build_fusion(rows, asr, speakers, hidden, threshold, *, f16_projection_input=False):
    if (any(type(n) is not int or n < 1 for n in (rows, asr, speakers, hidden))
            or not math.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("invalid PEE fusion dimensions or speaker threshold")
    graph = Graph("pee_fusion", rows, asr, 1, hidden)
    graph.buffers["speaker_probs"] = {"shape": [rows, speakers]}
    count = rows * speakers
    graph.op("activity", "threshold_rows_checked", "threshold_rows_checked_f32",
             {"input": "external:speaker_probs"}, speakers,
             {"input_elements": count, "output_elements": count, "elements": count},
             N=count, threshold=threshold)
    graph.norm("diar_norm", "activity", speakers, "fusion.diar_norm")
    graph.norm("asr_norm", "external:input", asr, "fusion.asr_norm")
    key = "fusion.diar_kernel"
    graph.weight(key, asr, speakers)
    node = linear("infusion", "diar_norm", "infusion", speakers, asr, rows, "unused")
    node.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32",
                weight_refs={"weight": key})
    del node["params"]["call_constants"]["linear_bias_elements"]
    graph.buffers["infusion"] = {"shape": [rows, asr]}
    graph.ops.append(node)
    graph.add("fused", "asr_norm", "infusion", asr)
    projection_input = "fused"
    if f16_projection_input:
        projection_input = "rounded"
        count = rows * asr
        graph.op(projection_input, "round_rows_fp16_checked", "round_rows_fp16_checked_f32",
                 {"input": "fused"}, asr,
                 {"input_elements": count, "output_elements": count, "elements": count}, N=count)
    graph.project("audio_prefix", projection_input, asr, hidden, "fusion.proj")
    return graph.finish()


def read_fusion(path):
    """Import exact released fusion roles; transpose only the speaker kernel."""
    keys = ("pee.asr.d_model", "pee.diar.num_speakers", "pee.fusion.proj_dim",
            "pee.fusion.speaker_activity_threshold")
    with path.open("rb") as stream:
        reader = GGUFReader(stream)
        if stream.read(4) != b"GGUF" or reader.u32() != 3:
            raise GGUFError("expected GGUF v3")
        count, fields = reader.u64(), reader.u64()
        meta, tensors, start = read_gguf_directory(
            reader, fields, count, {*keys, "general.architecture", "general.alignment"},
        )
        if meta.get("general.architecture") != "pee" or any(k not in meta for k in keys):
            raise GGUFError("missing PEE fusion metadata")
        geometry = tuple(meta[key] for key in keys)
        graph = build_fusion(1, *geometry)
        validate_gguf_payload(tensors, start, meta.get("general.alignment", 32), reader.file_size(),
                              require_known_sizes=True)
    weights = {}
    for name, (shape, _) in graph.weights.items():
        tensor = tensors.get(name)
        transposed = name == "fusion.diar_kernel"
        dims = tuple(shape) if transposed else tuple(reversed(shape))
        storage = {GGML_TYPE_F32: "<f4"}
        if name == "fusion.proj.weight":
            storage[GGML_TYPE_F16] = "<f2"
        if tensor is None or tensor.dims != dims or tensor.ggml_type not in storage:
            raise GGUFError(f"{name}: invalid PEE fusion tensor shape or dtype")
        raw = np.memmap(path, mode="r", dtype=storage[tensor.ggml_type],
                        offset=start + tensor.offset, shape=dims[::-1])
        weights[name] = np.ascontiguousarray(raw.T if transposed else raw, dtype=np.float32)
    return geometry, weights, tensors["fusion.proj.weight"].ggml_type == GGML_TYPE_F16
