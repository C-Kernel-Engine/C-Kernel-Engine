"""Generate Sage's hybrid prefill without changing Qwen's BF16 recurrence."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

from version.v8.decision.run_sage_decision import GEOMETRY
from version.v8.scripts import ck_run_v8

PROFILE = "qwen35_bidirectional_bf16"


def prefill_manifest(manifest):
    prepared = deepcopy(manifest)
    cfg = prepared["config"]
    graph = prepared["template"]
    if (
        graph.get("name") != "qwen35"
        or (cfg["embed_dim"], cfg["num_layers"]) not in GEOMETRY.values()
        or cfg["recurrent_qkv_weight_dtype"] != "bf16"
        or cfg["hybrid_block_pattern"]
        != (["recurrent"] * 3 + ["full_attention"]) * (cfg["num_layers"] // 4)
    ):
        raise ValueError("expected Sage BF16 geometry")
    graph["name"] = PROFILE
    graph["contract"]["positioned_feature_prefill"] = {
        "kernel_id": "mrope_qk_text_imrope_positions_bf16_pytorch_storage",
        "contract_id": "text_imrope_positions_bf16_input_pytorch_bf16_compute_bf16_output",
    }
    graph["contract"]["attention_contract"]["causal"] = False
    graph["kernels"]["attn_prefill"] = (
        "attention_forward_full_head_major_gqa_sdpa_bf16_storage"
    )
    for key in ("decoder.attention", "decoder.attention_bf16_pytorch"):
        del graph["required_contracts"][key]["phases"]["prefill"]
    return prepared


def build_vision(out, image):
    from version.v8.scripts.run_multimodal_bridge_v8 import _compile_encoder_runtime

    manifest_path = out / "weights_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    cfg = manifest["config"]
    if cfg.get("arch") != "qwen3_vl_vision" or (
        cfg["embed_dim"],
        cfg["head_dim"],
        cfg["num_layers"],
    ) not in {(768, 64, 12), (1024, 64, 24), (1152, 72, 27)}:
        raise ValueError("expected Sage vision geometry")
    cfg["vision_attention_reduction_policy"] = "portable_tiled_sdpa"
    return _compile_encoder_runtime(
        None,
        out,
        manifest,
        manifest_path,
        out / "weights.bump",
        out / "config.json",
        image,
        image_min_tokens=64,
        image_max_tokens=16384,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--vision", type=Path, help="Converted vision directory")
    parser.add_argument(
        "--image", type=Path, help="Set encoder geometry from this image"
    )
    args = parser.parse_args()
    if bool(args.vision) != bool(args.image):
        parser.error("supply --vision and --image together")
    if (
        args.manifest.resolve() == (args.out / "weights_manifest.json").resolve()
        or not 2 <= args.context <= 32768
    ):
        parser.error("use separate output and context in [2,32768]")
    prepared = prefill_manifest(json.loads(args.manifest.read_text()))
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "weights_manifest.json"
    dest.write_text(json.dumps(prepared))
    paths = ck_run_v8.step_build_ir(
        dest,
        args.out,
        context_len=args.context,
        prefill_chunk_len=args.context,
        logits_layout="full",
        prefill_policy="batched",
        refresh_circuit=False,
    )
    ck_run_v8.step_compile(ck_run_v8.step_codegen(args.out, paths), args.out)
    if args.vision:
        build_vision(args.vision, args.image)
