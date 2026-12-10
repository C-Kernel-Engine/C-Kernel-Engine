#!/usr/bin/env python3
"""Connect Qwen3-TTS codec's third upsample and three residual units."""

from __future__ import annotations

from pathlib import Path

from build_qwen3_tts_codec_decoder_stage import append_decoder_stage
from build_qwen3_tts_codec_second_decoder_block_circuit import (
    build_circuit as second_block_circuit,
)

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "version/v8/circuits/generated/qwen3_tts_codec_third_decoder_block_bounded_generated.json"


def build_circuit(*, frames: int = 46, vocabulary: int = 2048,
                  codebook_width: int = 256, output_width: int = 512,
                  acoustic_codebooks: int = 15, latent_width: int = 1024,
                  hidden_width: int = 512, heads: int = 16,
                  head_dim: int = 64, sliding_window: int = 72,
                  intermediate_width: int = 1024, layers: int = 8,
                  depthwise_kernel: int = 7, expansion: int = 4,
                  decoder_width: int = 1536, ingress_kernel: int = 7,
                  decoder_upsample_rate: int = 8,
                  second_decoder_upsample_rate: int = 5,
                  third_decoder_upsample_rate: int = 4) -> dict:
    if (isinstance(third_decoder_upsample_rate, bool)
            or not isinstance(third_decoder_upsample_rate, int)
            or third_decoder_upsample_rate < 1):
        raise ValueError("third decoder upsample rate must be positive")
    if decoder_width % 8:
        raise ValueError("decoder width must be divisible by eight")
    graph = second_block_circuit(
        frames=frames, vocabulary=vocabulary, codebook_width=codebook_width,
        output_width=output_width, acoustic_codebooks=acoustic_codebooks,
        latent_width=latent_width, hidden_width=hidden_width, heads=heads,
        head_dim=head_dim, sliding_window=sliding_window,
        intermediate_width=intermediate_width, layers=layers,
        depthwise_kernel=depthwise_kernel, expansion=expansion,
        decoder_width=decoder_width, ingress_kernel=ingress_kernel,
        decoder_upsample_rate=decoder_upsample_rate,
        second_decoder_upsample_rate=second_decoder_upsample_rate)
    graph["name"] = "qwen3_tts_codec_third_decoder_block_bounded"
    graph["native_entry"]["function"] = "ck_qwen3_tts_codec_third_decoder_block_bounded"
    graph["contract"]["runtime_invariants"]["third_decoder_upsample_rate"] = third_decoder_upsample_rate
    append_decoder_stage(
        graph, stage_name="third", decoder_block=3,
        input_name="decoder_second_residual_2_output",
        input_channels=decoder_width // 4,
        input_frames=frames * 4 * decoder_upsample_rate * second_decoder_upsample_rate,
        rate=third_decoder_upsample_rate)
    return graph


def main():
    import sys
    sys.path.insert(0, str(ROOT / "version/v8/scripts"))
    from export_diagnostic_circuit_v8 import emit_snapshot

    emit_snapshot(build_circuit, OUTPUT, __doc__)


if __name__ == "__main__":
    main()
