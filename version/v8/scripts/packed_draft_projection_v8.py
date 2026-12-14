"""Bind a packed draft-only projection between BF16 circuit boundaries."""

from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_conversion
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    ggml_row_bytes,
)

TYPES = {"Q4_K": GGML_TYPE_Q4_K, "Q5_K": GGML_TYPE_Q5_K, "Q6_K": GGML_TYPE_Q6_K, "Q8_0": GGML_TYPE_Q8_0}


def packed_draft_ops(rows, width, vocab, precision, source, weight, output, buffer):
    if precision not in TYPES or width % (32 if precision == "Q8_0" else 256):
        raise ValueError("unsupported packed draft geometry")
    provider = f"linear_rows_{precision.lower()}_checked"
    wide = buffer(output + "_input_f32", [rows, width], "fp32")
    logits = buffer(output + "_f32", [rows, vocab], "fp32")
    return [
        bf16_conversion(wide, source, wide, rows * width, "fp32"),
        {
            "id": logits,
            "op": provider,
            "kernel": provider + "_f32",
            "returns_status": True,
            "weight_refs": {"weight": weight},
            "graph_slots": {"inputs": {"input": wide}, "outputs": {"output": logits}},
            "params": {
                "M": rows,
                "K": width,
                "N": vocab,
                "call_constants": {
                    "rows": rows,
                    "width": width,
                    "channels": vocab,
                    "weight_bytes": vocab * ggml_row_bytes(TYPES[precision], width),
                    "input_elements": rows * width,
                    "output_elements": rows * vocab,
                },
            },
        },
        bf16_conversion(output, logits, buffer(output, [rows, vocab]), rows * vocab, "bf16"),
    ]
