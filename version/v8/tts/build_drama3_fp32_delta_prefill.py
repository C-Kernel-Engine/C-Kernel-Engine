"""Build a diagnostic Drama 3 backbone with the publisher's prefill precision."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from version.v8.scripts import ck_run_v8


def prefill_manifest(manifest):
    if manifest.get("config", {}).get("artifact_scope") != "fish_omni_text_backbone":
        raise ValueError("expected a converted Fish Omni text backbone manifest")
    prepared = deepcopy(manifest)
    graph = prepared["template"]
    if graph.get("name") != "qwen35":
        raise ValueError("expected the Qwen3.5 backbone template")
    graph["name"] = "qwen35_fp32_normalized_delta"

    contracts = graph["required_numerical_contracts"]
    bf16_norm = contracts["decoder.recurrent_qk_l2_norm_bf16_pytorch"]
    fp32_norm = deepcopy(bf16_norm)
    del bf16_norm["phases"]["prefill"]
    fp32_norm["operation_interface"] = "recurrent_qk_l2_norm.fp32_inplace.v1"
    fp32_norm["phases"] = {
        "prefill": {
            "contract_id": "recurrent_qk_l2_pytorch_fp32_reduce_fp32_output",
            "validation": "validated",
            "evidence": "Compute Q/K normalization in FP32 before the recurrence.",
        },
    }
    contracts["decoder.recurrent_qk_l2_norm_fp32_prefill"] = fp32_norm
    contracts["decoder.recurrent_core_bf16_pytorch"]["phases"]["prefill"] = {
        "contract_id": "gated_deltanet_grouped_chunk64_fp32_qk_beta_bf16_output",
        "validation": "observed",
        "evidence": "Replay FP32-normalized Q/K and FP32 sigmoid on this diagnostic path.",
    }

    for block in graph["block_types"].values():
        for op in block.get("body", {}).get("ops_by_kind", {}).get("recurrent", []):
            if isinstance(op, dict) and op.get("op") == "recurrent_core":
                slots = op.get("graph_slots_by_phase", {}).get("prefill")
                if slots:
                    del slots["inputs"]["packed_qkv"]
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=512)
    args = parser.parse_args()
    destination = args.out / "weights_manifest.json"
    if destination.resolve() == args.manifest.resolve():
        parser.error("--out must be separate from the original converted weights")
    prepared = prefill_manifest(json.loads(args.manifest.read_text()))
    args.out.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(prepared) + "\n")
    ir = ck_run_v8.step_build_ir(destination, args.out, context_len=args.context,
                                 logits_layout="last", refresh_circuit=False)
    source = ck_run_v8.step_codegen(args.out, ir)
    ck_run_v8.step_compile(source, args.out)


if __name__ == "__main__":
    main()
