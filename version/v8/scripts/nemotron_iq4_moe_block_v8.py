"""Author and import an IQ4_NL Nemotron-H MoE block for checked generated replay."""

from dataclasses import dataclass
import math

import numpy as np

from version.v8.scripts.checked_circuit_authoring_v8 import Graph, sigmoid_router_graph
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_F32, GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0, GGUFError, GGUFReader,
    ggml_row_bytes, ggml_tensor_bytes, read_gguf_directory,
)


@dataclass(frozen=True)
class MoEBlock:
    width: int
    inner: int
    shared: int
    experts: int
    top_k: int
    scale: float
    epsilon: float

    def declarations(self, layer):
        h, i, s, e = self.width, self.inner, self.shared, self.experts
        prefix = f"blk.{layer}."
        return {prefix + suffix: spec for suffix, spec in {
            "attn_norm.weight": ([h], "F32"),
            "ffn_gate_inp.weight": ([e, h], "F32"),
            "exp_probs_b.bias": ([e], "F32"),
            "ffn_up_exps.weight": ([e, i, h], "IQ4_NL"),
            "ffn_down_exps.weight": ([e, h, i], "IQ4_NL"),
            "ffn_up_shexp.weight": ([s, h], "Q8_0"),
            "ffn_down_shexp.weight": ([h, s], "Q8_0"),
        }.items()}


def read_block(header, layer=1, *, payload=None, payload_start=0):
    """Read the complete file or a diagnostic range with an explicit absolute start."""
    prefix = "nemotron_h_moe."
    keys = [prefix + field for field in (
        "embedding_length", "expert_feed_forward_length", "expert_shared_feed_forward_length",
        "expert_count", "expert_used_count", "expert_weights_scale", "attention.layer_norm_rms_epsilon",
        "expert_group_count", "expert_group_used_count", "expert_shared_count", "expert_weights_norm",
        "block_count",
    )]
    with header.open("rb") as stream:
        reader = GGUFReader(stream)
        if stream.read(4) != b"GGUF" or reader.u32() != 3:
            raise GGUFError("expected GGUF v3")
        tensors, fields = reader.u64(), reader.u64()
        meta, directory, start = read_gguf_directory(
            reader, fields, tensors, {*keys, "general.architecture", "general.alignment"}
        )
    if meta.get("general.architecture") != "nemotron_h_moe" or any(k not in meta for k in keys):
        raise GGUFError("missing Nemotron-H MoE metadata")
    values = [meta[k] for k in keys]
    geometry = MoEBlock(*values[:7])
    if (any(type(v) is not int or v < 1 for v in values[:5])
            or geometry.width % 32 or geometry.inner % 32 or geometry.shared % 32
            or max(geometry.width, geometry.inner, geometry.shared) > 8192
            or not geometry.top_k <= geometry.experts <= 1024
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values[5:7])
            or values[7:10] != [1, 1, 1] or values[10] is not True or type(values[11]) is not int
            or not 0 <= layer < values[11]):
        raise GGUFError("unsupported Nemotron-H MoE geometry or routing policy")
    if payload is None:
        if payload_start != 0:
            raise ValueError("nonzero payload start requires a range file")
        payload = header
    if type(payload_start) is not int or payload_start < 0:
        raise ValueError("expected a nonnegative range start")
    payload_size = payload.stat().st_size
    alignment = meta.get("general.alignment", 32)
    kinds = {"F32": GGML_TYPE_F32, "IQ4_NL": GGML_TYPE_IQ4_NL, "Q8_0": GGML_TYPE_Q8_0}
    weights = {}
    declarations = geometry.declarations(layer)
    offsets = sorted(t.offset for t in directory.values())
    if len(offsets) != len(set(offsets)):
        raise GGUFError("duplicate tensor payload offset")
    following = dict(zip(offsets, offsets[1:]))
    for name, (shape, storage) in declarations.items():
        info = directory.get(name)
        if info is None or tuple(reversed(info.dims)) != tuple(shape) or info.ggml_type != kinds[storage]:
            raise GGUFError(f"{name}: expected {storage} with shape {shape}")
        size = ggml_tensor_bytes(info)
        offset = start + info.offset - payload_start
        if (info.offset % alignment or info.offset + size > following.get(info.offset, info.offset + size)
                or offset < 0 or offset + size > payload_size):
            raise GGUFError(f"{name}: invalid or truncated payload span")
        weights[name] = np.memmap(payload, mode="r", dtype="<f4" if storage == "F32" else "u1",
                                  offset=offset, shape=tuple(shape) if storage == "F32" else (size,))
    return geometry, weights


def build_block(rows, geometry, layer=1, *, q8_activations=False):
    """Declare RMSNorm, normalized sigmoid routing, shared/routed ReLU2, and residual."""
    m = geometry
    h, i, s, e, k = m.width, m.inner, m.shared, m.experts, m.top_k
    block = f"blk.{layer}."
    graph, config, _ = sigmoid_router_graph(
        "nemotron_iq4_moe", rows, h, e, k, m.scale,
        block + "ffn_gate_inp.weight", block + "exp_probs_b.bias",
    )
    author = Graph("nemotron_iq4_moe", rows, h, 1, i)
    author.buffers.pop("input")
    elements = rows * h
    author.op("moe_norm", "rmsnorm_rows_checked", "rmsnorm_rows_checked_f32",
              {"input": "external:hidden"}, h, {
                  "input_elements": elements, "input_stride": h, "gamma_elements": h,
                  "output_elements": elements, "output_stride": h, "rows": rows, "width": h,
              }, refs={"gamma": block + "attn_norm.weight"}, R=rows, C=h, eps=m.epsilon)
    routing = graph["block_types"]["block"]["body"]["ops"]
    routing[0]["graph_slots"]["inputs"]["input"] = "moe_norm"

    matrix = e * i * ggml_row_bytes(GGML_TYPE_IQ4_NL, h)
    provider = "routed_relu2_experts_checked_iq4_nl"
    work = elements + i
    if q8_activations:
        provider += "_q8_activation"
        packed_bytes = ggml_row_bytes(GGML_TYPE_Q8_0, h) + ggml_row_bytes(GGML_TYPE_Q8_0, i)
        work += (packed_bytes + 3) // 4
    author.op("routed", "routed_relu2_experts_checked", provider, {
        "hidden": "moe_norm", "ids": "indices", "route_weights": "route_weights",
    }, h, {
        "rows": rows, "width": h, "inner": i, "experts": e, "top_k": k,
        "hidden_elements": elements, "id_elements": rows * k, "route_elements": rows * k,
        "up_bytes": matrix, "down_bytes": matrix, "output_elements": elements,
        "work_elements": work,
    }, refs={"up": block + "ffn_up_exps.weight", "down": block + "ffn_down_exps.weight"},
       R=rows, H=h, I=i, E=e, K=k, W=work)

    def shared(name, source, wi, wo, role):
        row_bytes = ggml_row_bytes(GGML_TYPE_Q8_0, wi)
        scalars = {
            "input_elements": rows * wi, "output_elements": rows * wo,
            "weight_bytes": wo * row_bytes, "rows": rows, "width": wi, "channels": wo,
        }
        variant = "f32"
        if q8_activations:
            variant = "q8_activation"
            scalars["activation_bytes"] = rows * (row_bytes + wo * 4)
        author.op(name, "linear_rows_q8_0_checked", f"linear_rows_q8_0_checked_{variant}",
                  {"input": source}, wo, scalars,
                  refs={"weight": block + f"ffn_{role}_shexp.weight"}, M=rows, K=wi, N=wo)

    shared("shared_up", "moe_norm", h, s, "up")
    author.op("shared_activation", "relu2_rows_checked", "relu2_rows_checked_f32",
              {"input": "shared_up"}, s, {
                  "input_elements": rows * s, "output_elements": rows * s, "rows": rows, "width": s,
              }, R=rows, C=s)
    shared("shared", "shared_activation", s, h, "down")
    author.add("moe_out", "routed", "shared", h)
    author.add("block_out", "moe_out", "external:hidden", h)
    graph["block_types"]["block"]["body"]["ops"] = author.ops[:1] + routing + author.ops[1:]
    graph["activation_buffers"].update(author.buffers)
    graph["activation_bindings"].update({name: name for name in author.buffers})
    config["activation_buffer_dtypes"].update(dict.fromkeys(author.buffers, "fp32"))
    return graph, config, m.declarations(layer)
