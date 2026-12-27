"""Compare repeated in-process CKE calls with and without retained model initialization."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
import run_multimodal_bridge_v8 as bridge


def run(enc, dec, report, image, resident, steps):
    start = time.perf_counter()
    vision = bridge._run_encoder(enc, "checker", image_path=image, resident=resident)
    if vision["prefix_tokens"] != report["prefix_tokens"]:
        raise ValueError("visual token count changed")
    # Force one additional sample because the last sampled ID is never evaluated.
    ids = report["generated_token_ids"]
    forced = [ids[i % len(ids)] for i in range(steps + 1)] if steps else None
    result = bridge._run_decoder(
        dec, vision["embeddings"], vision["prefix_tokens"], report["prompt_tokens_after_image"],
        tokens_before=report["prompt_tokens_before_image"], prefix_embed_dim=vision["embed_dim"],
        prefix_grid=(vision["prefix_grid_x"], vision["prefix_grid_y"]),
        prefix_text_pos=report["prefix_text_pos"], prefix_decode_policy=report["prefix_decode_policy"],
        bridge_runtime="decode-staged", bridge_generation_mode="incremental-decode",
        max_tokens=steps + 1 if steps else 32, stop_token_ids=report["stop_token_ids"],
        forced_generation_token_ids=forced, resident=resident)
    wall = time.perf_counter() - start
    if result["generated_token_ids"] != (forced or ids):
        raise ValueError("decode replay mismatch")
    if not steps and result["generation_stop_reason"] != report["generation_stop_reason"]:
        raise ValueError("stop mismatch")
    logits = result["logits"]
    if not all(map(math.isfinite, logits)):
        raise ValueError("nonfinite logits")
    return dict(seconds=wall, encoder=vision["timings"], decoder=result["timings"],
                embedding_sha256=hashlib.sha256(vision["embeddings"]).hexdigest(),
                logits_sha256=hashlib.sha256(logits).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("workdir", "model", "mmproj", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=0)
    args = parser.parse_args()
    work = args.workdir.resolve()
    report = json.loads((work / "bridge_report.json").read_text())
    if (report["generated_text"].strip() != "17" or not report["generated_token_ids"]
            or report["bridge_runtime"] != "decode-staged"
            or report["bridge_generation_mode"] != "incremental-decode"
            or args.rounds < 1 or args.steps < 0 or report["total_prefill_tokens"] + args.steps + 1 > 1024):
        parser.error("requires the Qwen3-VL store-number CLI fixture and available context")
    image = ROOT / "version/v8/test_assets/v8_ocr_receipt.ppm"
    enc = bridge._prepare_encoder_runtime(args.mmproj.resolve(), work / "encoder",
                                          image_path=image, image_min_tokens=128)
    dec = bridge._prepare_decoder_runtime(args.model.resolve(), work / "decoder", context_override=1024)
    rows = []
    for mode in ("fresh", "resident"):
        with bridge._ResidentBridgeModels() as models:
            for i in range(args.rounds + 1):
                row = run(enc, dec, report, image, models if mode == "resident" else None, args.steps)
                if any(row[stage]["model_reused"] != (mode == "resident" and i > 0)
                       for stage in ("encoder", "decoder")):
                    raise ValueError("unexpected initialization route")
                if rows and any(row[k] != rows[0][k] for k in ("embedding_sha256", "logits_sha256")):
                    raise ValueError("replay changed vision embeddings or returned logits")
                rows.append(dict(mode=mode, round=i, **row))
                print(mode, i, row["seconds"], flush=True)
    args.out.write_text(json.dumps(dict(forced_decode_steps=args.steps, samples=rows),
                                   indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
