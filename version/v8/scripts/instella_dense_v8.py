"""Dense Instella-3B Q8_0 prefill and cached decode, distinct from Instella MoE/MLA."""

import math
from pathlib import Path

import mmap
import sys

from version.v8.scripts.checked_transformer_authoring_v8 import transformer_stack
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_F32, GGML_TYPE_Q8_0, GGUFReader, ggml_row_bytes, ggml_tensor_bytes,
    read_gguf_directory, validate_gguf_payload,
)
from version.v8.scripts.packed_attention_inputs_v8 import PackedGraph


def decoder(rows, *, width=2560, heads=32, inner=6912, layers=36, vocab=50304, eps=1e-5, capacity=None):
    if (any(type(x) is not int or x <= 0 for x in (rows, width, heads, inner, layers, vocab))
            or rows > 4096 or width % 32 or inner % 32 or not math.isfinite(eps) or eps <= 0):
        raise ValueError("unsupported Instella geometry")
    cached = capacity is not None
    if cached and (type(capacity) is not int or not 1 <= capacity <= 4096 or rows != 1):
        raise ValueError("cached decode requires one row and capacity in [1, 4096]")
    context = capacity if cached else rows
    g = PackedGraph("instella_dense_decode" if cached else "instella_dense", rows, width, heads, inner)
    if cached:
        g.circuit["native_entry"]["params"].append({"c_type": "size_t", "name": "position"})
    g.buffers.clear()
    g.buffers["ids"] = {"shape": [rows]}
    g.weights["token_embd.weight"] = ([vocab, width], "Q8_0")
    g.op("embedded", "embedding_lookup_q8_0_checked", "embedding_lookup_q8_0_checked_f32",
         {"ids": "external:ids"}, width,
         dict(tokens=rows, vocabulary=vocab, width=width, ids_elements=rows,
              table_bytes=vocab * ggml_row_bytes(GGML_TYPE_Q8_0, width), output_elements=rows * width),
         refs={"table": "token_embd.weight"}, T=rows, V=vocab, C=width)
    # Bind the shared transformer stack to GGUF projections and insert
    # full-width Q and K norms before the token-to-head layouts.
    ops, shapes = transformer_stack(tokens=rows, width=width, heads=heads, kv_heads=heads,
                                    depth=layers, inner=inner, source="embedded",
                                    weight_namespace="model", output="normalized",
                                    window=context, rope_base=10000., epsilon=eps,
                                    sequence_buffers=g.buffers if cached else None)
    g.buffers.update({key: {"shape": value} for key, value in shapes.items()})
    names = dict(q="attn_q", k="attn_k", v="attn_v", attention_out="attn_output",
                 gate="ffn_gate", up="ffn_up", down="ffn_down", norm1="attn_norm", norm2="ffn_norm")
    for op in ops:
        name = op["id"]
        if not op.get("weight_refs"):
            g.ops.append(op)
            continue
        source = op["graph_slots"]["inputs"]["input"]
        if name == "normalized":
            g.normalize(name, source, "output_norm.weight", width, eps)
            continue
        layer, role = name.removeprefix("layer").split("_", 1)
        key = f"blk.{int(layer)}.{names[role]}"
        if role in ("norm1", "norm2"):
            g.normalize(name, source, key + ".weight", width, eps)
            continue
        raw = name + "_raw" if role in ("q", "k") else name
        g.packed(raw, source, key + ".weight", op["params"]["K"], op["params"]["N"], "Q8_0")
        if raw != name:
            g.normalize(name, raw, key + "_norm.weight", width, eps)
    g.packed("logits", "normalized", "output.weight", width, vocab, "Q8_0")
    config = dict(num_layers=1, embed_dim=width, num_heads=heads, num_kv_heads=heads,
                  head_dim=width // heads, intermediate_size=inner, context_length=context,
                  max_seq_len=context, vocab_size=vocab, activation_buffer_dtypes={"ids": "i32"})
    return g.finish(), config


def load_q8(path, rows, *, capacity=None):
    """Validate all GGUF tensor names, shapes, types and spans before mapping."""
    path = Path(path)
    with path.open("rb") as file:
        reader = GGUFReader(file)
        if reader._read_exact(4) != b"GGUF" or reader.u32() != 3:
            raise ValueError("expected GGUF v3")
        count = reader.u64()
        meta, tensors, base = read_gguf_directory(reader, reader.u64(), count, None)
        validate_gguf_payload(tensors, base, meta.get("general.alignment", 32),
                              path.stat().st_size, require_known_sizes=True)
    geometry = {"embedding_length": 2560, "attention.head_count": 32, "attention.head_count_kv": 32,
                "feed_forward_length": 6912, "block_count": 36, "context_length": 4096,
                "rope.dimension_count": 80}
    if (meta.get("general.architecture") != "instella"
            or any(meta.get("instella." + k) != v for k, v in geometry.items())
            or meta.get("instella.rope.scaling.type", "none") != "none"
            or meta.get("instella.rope.freq_base", 10000.) != 10000.
            or len(meta["tokenizer.ggml.tokens"]) != 50304):
        raise ValueError("expected dense Instella-3B with unscaled rotary positions")
    graph, config = decoder(rows, capacity=capacity, eps=meta["instella.attention.layer_norm_rms_epsilon"])
    if tensors.keys() != graph.weights.keys():
        raise ValueError("incomplete or unexpected GGUF tensor inventory")
    if sys.byteorder != "little":
        raise ValueError("packed GGUF replay requires little-endian storage")
    with path.open("rb") as stream:
        data = memoryview(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ))
    weights = {}
    for name, (shape, storage) in graph.weights.items():
        tensor = tensors[name]
        expected = {"F32": GGML_TYPE_F32, "Q8_0": GGML_TYPE_Q8_0}[storage]
        if tensor.ggml_type != expected or list(reversed(tensor.dims)) != shape:
            raise ValueError(f"unexpected shape or storage for {name}")
        start = base + tensor.offset
        span = data[start:start + ggml_tensor_bytes(tensor)]
        weights[name] = span.cast("f", shape) if storage == "F32" else span
    return graph, config, weights
