#!/usr/bin/env python3
"""Run generated Capra-v3 BF16 navigation, with optional CPU Transformers comparison."""

import argparse
from array import array
import hashlib
import json
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np


MAX_PREFILL_ERROR = 0.25
MIN_PREFILL_COSINE = 0.999

ASK = (
    "Where should you go next to stay on track? Output the next waypoint's pixel coordinates "
    "(u v) in the current image and the relative facing direction at that waypoint "
    "(yaw, integer degrees, positive = right). Output STOP when finished."
)


def parse_navigation(text, *, coord_norm, width=720, height=640):
    """Interpret the publisher's output in its native sensor coordinates."""
    arrows = [value for value in text if value in "↑←→"]
    if arrows:
        return {"kind": "turn", "steps": arrows}
    if "STOP" in text.upper():
        return {"kind": "stop"}
    integers = re.findall(r"-?[0-9]+", text)
    if len(integers) < 3:
        return {"kind": "invalid"}
    u, v, yaw = map(int, integers[:3])
    if coord_norm:
        u, v = round(u / 1000 * width), round(v / 1000 * height)
    return {"kind": "waypoint", "u": u, "v": v, "yaw_left_degrees": (yaw + 180) % 360 - 180}


def history_indices(observations):
    if observations <= 0:
        return []
    return np.unique(np.linspace(0, observations - 1, 8, dtype=int)).tolist()


def navigation_prompt(processor, image, goal, history=()):
    instruction = json.dumps(
        {"goal": {"type": "area", "value": goal}, "route": [], "constraints": [],
         "end_pose": [], "quality": 5},
        separators=(",", ":"),
    )
    question = f"You are an autonomous navigation assistant.\n{instruction}\n{ASK}\n"
    content = [{"type": "text", "text": question}]
    if history:
        content.append({"type": "text", "text": "These are your historical observations: "})
        for observation in history:
            content.extend([{"type": "image", "image": observation}, {"type": "text", "text": "\n"}])
        content.append({"type": "text", "text": ". "})
    content.extend([
        {"type": "text", "text": "you can see "},
        {"type": "image", "image": image},
        {"type": "text", "text": "."},
    ])
    return processor.apply_chat_template([{"role": "user", "content": content}],
                                         tokenize=False, add_generation_prompt=True)


def measure_reference(checkpoint, inputs, prompt_tokens):
    import torch
    from transformers import Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).eval()
    started = perf_counter()
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=32, do_sample=False,
                                temperature=None, top_k=None, top_p=None,
                                return_dict_in_generate=True, output_scores=True)
        elapsed = perf_counter() - started
        features = model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"], return_dict=True)
        prefix = torch.cat([torch.cat(features.pooler_output), *features.deepstack_features], dim=-1).float().numpy()
    return (
        result.sequences[0, prompt_tokens:].tolist(),
        [row[0].float().numpy().copy() for row in result.scores],
        prefix,
        elapsed,
    )


def replay(args):
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    import run_multimodal_bridge_v8 as bridge
    from compare_qwen3vl_bf16_vision_hidden_v8 import _qwen3vl_processor_pixels_to_planar

    if args.threads < 1:
        raise ValueError("thread count must be positive")
    for name in ("CK_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    torch.set_num_threads(args.threads)
    history = [args.history[index] for index in history_indices(len(args.history))]
    if history and not args.history_encoder:
        raise ValueError("provide --history-encoder when using camera history")

    def load_frame(path, size):
        with Image.open(path) as source:
            return source.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)

    images = [load_frame(path, 256) for path in history] + [load_frame(args.frame, 512)]
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    config = json.loads((args.checkpoint / "config.json").read_text())
    generation_config = json.loads((args.checkpoint / "generation_config.json").read_text())
    text = navigation_prompt(processor, images[-1], args.goal, images[:-1])
    inputs = processor(text=[text], images=images, return_tensors="pt")
    ids = inputs["input_ids"][0].tolist()
    image_indices = np.flatnonzero(np.asarray(ids) == config["image_token_id"])
    grids = [tuple(row) for row in inputs["image_grid_thw"].tolist()]
    image_runs = np.split(image_indices, np.flatnonzero(np.diff(image_indices) != 1) + 1)
    if len(image_runs) != len(grids) or any(not len(run) for run in image_runs):
        raise ValueError("expected a contiguous token span per image")
    eos_config = generation_config["eos_token_id"]
    eos = [eos_config] if isinstance(eos_config, int) else sorted(set(eos_config))
    coord_norm = config["coord_norm"]
    reference = None if args.native_only else measure_reference(args.checkpoint, inputs, len(ids))

    encoder = bridge._load_prebuilt_encoder_runtime(args.encoder)
    history_encoder = bridge._load_prebuilt_encoder_runtime(args.history_encoder) if history else None
    decoder = bridge._load_prebuilt_decoder_runtime(args.decoder, required_context=len(ids) + 32)
    paths = history + [args.frame]
    pixels = inputs["pixel_values"].numpy()
    offset = 0
    prefix = array("f")
    spans = []
    native_encoder_seconds = 0.0
    for index, (path, grid, run) in enumerate(zip(paths, grids, image_runs, strict=True)):
        runtime = history_encoder if index < len(history) else encoder
        # The bridge checks that adjacent libraries agree byte for byte with
        # the common engine that supplies their loaded symbols.
        runtime["engine_so"] = decoder["engine_so"]
        vision = json.loads(runtime["layout_path"].read_text())["config"]
        pixel_count = grid[0] * grid[1] * grid[2]
        planar = _qwen3vl_processor_pixels_to_planar(
            pixels[offset:offset + pixel_count], grid, patch_size=vision["patch_size"],
            temporal_patch_size=vision["temporal_patch_size"], merge_size=vision["spatial_merge_size"],
            height=vision["image_height"], width=vision["image_width"],
        )
        offset += pixel_count
        started = perf_counter()
        native_vision = bridge._run_encoder(runtime, "processor-planar", image_path=path, planar_override=planar)
        native_encoder_seconds += perf_counter() - started
        if native_vision["prefix_tokens"] != len(run):
            raise ValueError("vision output disagrees with the publisher's image span")
        prefix.extend(native_vision["embeddings"])
        spans.append((int(run[0]), native_vision["prefix_grid_x"], native_vision["prefix_grid_y"]))

    def native_decode(embeddings, forced=None):
        total_image_tokens = len(image_indices)
        options = {}
        after = ids
        if history:
            options["visual_spans"] = spans
        else:
            start, grid_x, grid_y = spans[0]
            after = ids[start + total_image_tokens:]
            options.update(tokens_before=ids[:start], prefix_grid=(grid_x, grid_y),
                           prefix_text_pos=start + max(grid_x, grid_y))
        return bridge._run_decoder(
            decoder, embeddings, total_image_tokens, after,
            prefix_embed_dim=native_vision["embed_dim"],
            prefix_decode_policy=native_vision["prefix_decode_policy"],
            bridge_runtime="decode-staged", bridge_generation_mode="incremental-decode",
            stop_token_ids=eos, max_tokens=32, generation_trace_top_k=5 if forced is not None else 0,
            forced_generation_token_ids=forced, **options,
        )

    def output(tokens, stop_token):
        text = processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        return {"text": text, "tokens": tokens, "stop_token": stop_token,
                "action": parse_navigation(text, coord_norm=coord_norm)}

    native = native_decode(prefix)
    actual = output(native["generated_token_ids"], native["generation_stop_token_id"])
    report = {
        "frame": str(args.frame.name), "frame_sha256": hashlib.sha256(args.frame.read_bytes()).hexdigest(),
        "goal": args.goal, "prompt_tokens": len(ids), "image_grid": grids[-1],
        "history": [{"frame": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in history],
        "visual_spans": spans,
        "cke": actual,
        "native_encoder_seconds": native_encoder_seconds,
        "native_decoder_timings": native["timings"],
    }
    if reference is None:
        return report

    oracle_ids, scores, ref_prefix, oracle_seconds = reference
    oracle_prefill = scores[0]
    prefix_values = np.frombuffer(prefix, dtype=np.float32).reshape(ref_prefix.shape)
    expected = output(oracle_ids[:-1], oracle_ids[-1]) if oracle_ids[-1] in eos else output(oracle_ids, None)
    prefill = np.asarray(native["logits"])
    if not np.isfinite(prefill).all() or not np.isfinite(oracle_prefill).all():
        raise ValueError("nonfinite prefill logits")
    prefill_error = float(np.max(np.abs(prefill - oracle_prefill)))
    prefill_cosine = float(np.dot(prefill, oracle_prefill) / (np.linalg.norm(prefill) * np.linalg.norm(oracle_prefill)))
    report.update({
        "reference": expected,
        "exact_generation": expected == actual and expected["stop_token"] is not None,
        "prefix_rmse": float(np.sqrt(np.mean((prefix_values - ref_prefix) ** 2))),
        "prefill_logit_max_abs": prefill_error,
        "prefill_logit_cosine": prefill_cosine,
        "prefill_pass": prefill_error <= MAX_PREFILL_ERROR and prefill_cosine >= MIN_PREFILL_COSINE,
        "cpu_reference_seconds": oracle_seconds,
    })
    if not report["exact_generation"]:
        same_prefix = native_decode(array("f", ref_prefix.ravel()), oracle_ids)
        same_history = native_decode(prefix, oracle_ids)
        oracle_top_ids = [int(np.argmax(row)) for row in scores]
        report["teacher_forced_top_ids"] = {
            "reference": oracle_top_ids,
            "native_prefix": [row["top_k"][0]["token_id"] for row in same_history["generation_logit_trace"]],
            "reference_prefix": [row["top_k"][0]["token_id"] for row in same_prefix["generation_logit_trace"]],
        }
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "encoder", "decoder", "frame", "output"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--goal", required=True)
    ap.add_argument("--history", type=Path, nargs="*", default=[], help="camera observations in chronological order")
    ap.add_argument("--history-encoder", type=Path)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--native-only", action="store_true", help="skip loading and running oracle model weights")
    args = ap.parse_args()
    report = replay(args)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    valid = report["cke"]["stop_token"] is not None and report["cke"]["action"]["kind"] != "invalid"
    return 0 if valid and (args.native_only or (report["exact_generation"] and report["prefill_pass"])) else 1


if __name__ == "__main__":
    raise SystemExit(main())
