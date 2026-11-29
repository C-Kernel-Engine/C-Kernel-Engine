"""Build a diagnostic Drama 3 backbone with the publisher's prefill precision."""

import argparse
import json
from pathlib import Path

from version.v8.scripts.deltanet_prefill_profiles_v8 import (
    compile_prefill_manifest, fp32_qk_prefill_manifest,
)


def prefill_manifest(manifest):
    if manifest.get("config", {}).get("artifact_scope") != "fish_omni_text_backbone":
        raise ValueError("expected a converted Fish Omni text backbone manifest")
    return fp32_qk_prefill_manifest(
        manifest, graph_name="qwen35_fp32_normalized_delta",
        recurrent_contract="gated_deltanet_grouped_chunk64_fp32_qk_beta_bf16_output",
    )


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
    compile_prefill_manifest(prepared, args.out, args.context)


if __name__ == "__main__":
    main()
