"""Compile the prepared REKI decoder weights with the positioned feature entry."""

import argparse
import json
from pathlib import Path

from ck_run_v8 import step_build_ir, step_codegen, step_compile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-len", type=int, required=True)
    args = parser.parse_args()
    source = args.weights_dir.resolve(strict=True)
    output = args.output.resolve()
    weights = (source / "weights.bump").resolve(strict=True)
    manifest = json.loads((source / "weights_manifest.json").read_text())
    manifest["template"]["contract"]["positioned_feature_prefill"] = {
        "kernel_id": "mrope_qk_text_imrope_positions_bf16_pytorch_storage",
        "contract_id": "text_imrope_positions_bf16_input_pytorch_bf16_compute_bf16_output",
    }
    output.mkdir(parents=True, exist_ok=True)
    weights_link = output / weights.name
    if weights_link.exists():
        if not weights_link.samefile(weights):
            raise ValueError("output directory uses a different weight artifact")
    else:
        weights_link.symlink_to(weights)
    manifest_path = output / "weights_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    paths = step_build_ir(
        manifest_path, output, context_len=args.context_len, prefill_chunk_len=args.context_len,
        logits_layout="full", prefill_policy="batched", refresh_circuit=False,
    )
    generated = step_codegen(output, paths)
    step_compile(generated, output)


if __name__ == "__main__":
    main()
