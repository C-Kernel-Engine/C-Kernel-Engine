"""Compile the diagnostic Karpo text backbone from converted BF16 weights."""

import argparse
import json
from pathlib import Path

from version.v8.scripts.deltanet_prefill_profiles_v8 import (
    compile_prefill_manifest, fp32_qk_prefill_manifest,
)


def prefill_manifest(manifest):
    config = manifest.get("config", {})
    geometry = config.get("embed_dim"), config.get("num_layers"), config.get("recurrent_qkv_weight_dtype")
    if geometry != (1024, 24, "bf16"):
        raise ValueError("expected the released Karpo 0.8B BF16 text geometry")
    prepared = fp32_qk_prefill_manifest(
        manifest, graph_name="qwen35_bidirectional_triangular",
        recurrent_contract="gated_deltanet_grouped_chunk64_fp32_qk_bf16_beta_triangular",
    )
    graph = prepared["template"]
    graph["contract"]["attention_contract"]["causal"] = False
    graph["kernels"]["attn_prefill"] = "attention_forward_full_head_major_gqa_sdpa_bf16_storage"
    for attention in ("decoder.attention", "decoder.attention_bf16_pytorch"):
        del graph["required_contracts"][attention]["phases"]["prefill"]
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=512)
    args = parser.parse_args()
    if (args.out / "weights_manifest.json").resolve() == args.manifest.resolve():
        parser.error("--out must be separate from the original converted weights")
    prepared = prefill_manifest(json.loads(args.manifest.read_text()))
    compile_prefill_manifest(prepared, args.out, args.context)


if __name__ == "__main__":
    main()
