#!/usr/bin/env python3
"""Join two CKE-generated Qwen speech-code frames to one codec invocation.

This is a fixed, non-EOS prefix for diagnosing connected waveform arithmetic.
It does not implement autonomous stopping or useful utterance synthesis.
"""

from __future__ import annotations


if __package__:
    from .diagnostic_circuit import emit_diagnostic
    from .build_qwen3_tts_second_generated_frame_circuit import (
        ROOT, build_circuit as generated_frames,
    )
    from .build_qwen3_tts_first_frame_waveform_circuit import attach_codec
else:
    from diagnostic_circuit import emit_diagnostic
    from build_qwen3_tts_second_generated_frame_circuit import (
        ROOT, build_circuit as generated_frames,
    )
    from build_qwen3_tts_first_frame_waveform_circuit import attach_codec

SNAPSHOT_SHA256 = "0bcaede0af9d6536aa50499f1a7b451235cc41760e31f70f330b1dc90db2a613"
OUTPUT = ROOT / "build/qwen3-tts-diagnostics/qwen3_tts_two_frame_waveform_bounded.json"
FRAMES = 2
SAMPLES = 3840


def build_circuit() -> dict:
    graph = generated_frames()
    graph["name"] = "qwen3_tts_two_frame_waveform_bounded"
    graph["native_entry"]["function"] = "ck_qwen3_tts_two_frame_waveform_bounded"
    # This graph appends codec calls after the second frame. Its full entry owns
    # that additional schedule; the frame-only segment boundaries do not.
    graph["native_entry"].pop("segments", None)
    graph["contract"]["runtime_invariants"].update({
        "generated_codec_frames": FRAMES,
        "generated_sample_count": SAMPLES,
        "two_frame_codec_connected": True,
        "generation_policy": "greedy_fixed_non_eos_prefix_with_repetition_penalty",
        "complete_text_to_wav": False,
        "audible_speech": False,
    })
    shapes, bindings = graph["activation_buffers"], graph["activation_bindings"]
    ids = {}
    pairs = [("semantic_ids", "talker_first_code_id",
              "second_talker_first_code_id")]
    pairs += [(f"acoustic_ids_{i}",
               "pred_predictor_codebook0_selected_id" if i == 0 else
               f"pred_step{i}_selected_id",
               "second_predictor_codebook0_selected_id" if i == 0 else
               f"second_step{i}_selected_id") for i in range(15)]
    ops = []
    for name, first, second in pairs:
        packed = "packed_" + name
        if shapes[first]["shape"] != [1] or shapes[second]["shape"] != [1]:
            raise ValueError(f"codebook scalar geometry differs: {name}")
        shapes[packed] = {"shape": [FRAMES]}
        bindings[packed] = packed
        ids[name] = packed
        ops.append({
            "id": "pack_" + name,
            "op": "concat_i32_checked", "kernel": "concat_i32_checked",
            "returns_status": True,
            "graph_slots": {"inputs": {"left": first, "right": second},
                            "outputs": {"output": packed}},
            "params": {"L": 1, "R": 1, "O": FRAMES,
                       "call_constants": {
                           "left_elements": 1, "left_count": 1,
                           "right_elements": 1, "right_count": 1,
                           "output_elements": FRAMES}},
        })
    graph["sequence"].append("pack_generated_codec_frames")
    graph["block_types"]["pack_generated_codec_frames"] = {
        "sequence": ["header", "body", "footer"], "header": [],
        "body": {"type": "dense", "ops": ops}, "footer": [],
    }
    return attach_codec(graph, frames=FRAMES, ids=ids)


def main() -> None:
    emit_diagnostic(build_circuit, OUTPUT, SNAPSHOT_SHA256, __doc__)


if __name__ == "__main__":
    main()
