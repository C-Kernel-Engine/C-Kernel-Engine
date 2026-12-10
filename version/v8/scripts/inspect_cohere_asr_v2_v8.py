#!/usr/bin/env python3
from __future__ import annotations

"""Validate a pinned Cohere ASR v2 checkpoint without loading its tensor payloads."""

import argparse
import hashlib
import json
import math
import struct
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
INVENTORY_PATH = ROOT / "version/v8/contracts/cohere_asr_v2_inventory.json"


def load_unique_json_bytes(raw: bytes, source: str) -> dict[str, Any]:
    def pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in values:
            if key in out:
                raise ValueError(f"{source}: duplicate JSON key {key!r}")
            out[key] = value
        return out

    value = json.loads(raw, object_pairs_hook=pairs)
    if not isinstance(value, dict):
        raise ValueError(f"{source}: expected a JSON object")
    return value


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_inventory(path: Path = INVENTORY_PATH) -> dict[str, Any]:
    return load_unique_json_bytes(path.read_bytes(), str(path))


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def validate_config(config: dict[str, Any], variant: dict[str, Any]) -> None:
    enc = config.get("encoder_config")
    dec = config.get("decoder_config")
    align = config.get("alignment_head_config")
    if not all(isinstance(value, dict) for value in (enc, dec, align)):
        raise ValueError("config: encoder_config, decoder_config, and alignment_head_config must be objects")
    checks = {
        "model_type": "cohere_asr_v2",
        "architectures": ["CohereAsrV2ForConditionalGeneration"],
        "dtype": "bfloat16",
        "vocab_size": 16384,
        "tie_word_embeddings": True,
        "is_encoder_decoder": True,
        "pad_token_id": 2,
        "bos_token_id": 4,
        "eos_token_id": 3,
        "decoder_start_token_id": 13764,
    }
    for key, expected in checks.items():
        _require_equal(config.get(key), expected, f"config.{key}")
    enc_checks = {
        "model_type": "cohere_asr_v2_encoder",
        "hidden_size": variant["encoder_width"],
        "num_hidden_layers": variant["encoder_layers"],
        "num_attention_heads": 8,
        "intermediate_size": variant["encoder_intermediate_width"],
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": True,
        "rms_norm_eps": 2.44140625e-10,
        "conv_kernel_size": 9,
        "convolution_bias": True,
        "subsampling_factor": 8,
        "subsampling_conv_channels": 256,
        "subsampling_conv_kernel_size": 3,
        "subsampling_conv_stride": 2,
        "num_mel_bins": 128,
        "attention_output_bias": True,
        "feed_forward_residual_scale": 0.5,
        "qk_norm": True,
        "subsampling_act": "silu",
    }
    for key, expected in enc_checks.items():
        _require_equal(enc.get(key), expected, f"config.encoder_config.{key}")
    _require_equal(enc.get("rope_parameters"), {"rope_type": "default", "rope_theta": 10000.0}, "config.encoder_config.rope_parameters")
    dec_checks = {
        "model_type": "cohere_asr_v2_decoder",
        "vocab_size": 16384,
        "hidden_size": 1024,
        "num_hidden_layers": variant["decoder_layers"],
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 3072,
        "hidden_act": "silu",
        "rms_norm_eps": 2.44140625e-10,
        "attention_bias": False,
        "mlp_bias": False,
        "max_position_embeddings": 4096,
        "pad_token_id": 2,
        "bos_token_id": 4,
        "eos_token_id": 3,
        "encoder_hidden_size": variant["encoder_width"],
    }
    for key, expected in dec_checks.items():
        _require_equal(dec.get(key), expected, f"config.decoder_config.{key}")
    _require_equal(dec.get("rope_parameters"), {"rope_type": "default", "rope_theta": 10000.0}, "config.decoder_config.rope_parameters")
    align_checks = {
        "model_type": "cohere_asr_v2_alignment_head",
        "word_timestamp_layer": 8,
        "vocab_size": 14965,
        "word_boundary_layer": variant["word_boundary_layer"],
        "hidden_size": 256,
        "kernel_size": 5,
        "word_boundary_dilations": [1, 2, 4, 8],
    }
    for key, expected in align_checks.items():
        _require_equal(align.get(key), expected, f"config.alignment_head_config.{key}")


def validate_processor(processor: dict[str, Any]) -> None:
    feature = processor.get("feature_extractor")
    if not isinstance(feature, dict):
        raise ValueError("processor.feature_extractor must be an object")
    expected_feature = {
        "feature_extractor_type": "CohereAsrFeatureExtractor",
        "feature_size": 128,
        "sampling_rate": 16000,
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 160,
        "preemphasis": 0.97,
        "padding_value": 0.0,
        "dither": 1e-5,
        "max_audio_clip_s": 35,
        "overlap_chunk_second": 5,
        "padding_side": "right",
        "return_attention_mask": True,
    }
    for key, expected in expected_feature.items():
        _require_equal(feature.get(key), expected, f"processor.feature_extractor.{key}")
    _require_equal(processor.get("processor_class"), "CohereAsrV2Processor", "processor.processor_class")
    _require_equal(processor.get("subsampling_factor"), 8, "processor.subsampling_factor")
    _require_equal(processor.get("word_boundary_window_frames"), 48, "processor.word_boundary_window_frames")
    _require_equal(processor.get("word_boundary_penalty"), 0.05, "processor.word_boundary_penalty")
    _require_equal(processor.get("word_boundary_min_duration_frames"), 6, "processor.word_boundary_min_duration_frames")
    _require_equal(
        processor.get("prompt_template"),
        ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>"],
        "processor.prompt_template",
    )
    slots = processor.get("prompt_slots")
    if not isinstance(slots, dict):
        raise ValueError("processor.prompt_slots must be an object")
    _require_equal(slots.get("transcript_mode"), {"values": ["verbatim", "clean"], "default": "verbatim"}, "processor.prompt_slots.transcript_mode")
    _require_equal(
        slots.get("language"),
        {"values": ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"], "default": None, "auto": "unklang"},
        "processor.prompt_slots.language",
    )


def _encoder_shapes(width: int, intermediate: int) -> dict[str, tuple[str, tuple[int, ...]]]:
    head = width // 8
    return {
        "conv.batch_norm.bias": ("BF16", (width,)),
        "conv.batch_norm.num_batches_tracked": ("I64", ()),
        "conv.batch_norm.running_mean": ("BF16", (width,)),
        "conv.batch_norm.running_var": ("BF16", (width,)),
        "conv.batch_norm.weight": ("BF16", (width,)),
        "conv.depthwise_conv.bias": ("BF16", (width,)),
        "conv.depthwise_conv.weight": ("BF16", (width, 1, 9)),
        "conv.pointwise_conv1.bias": ("BF16", (2 * width,)),
        "conv.pointwise_conv1.weight": ("BF16", (2 * width, width, 1)),
        "conv.pointwise_conv2.bias": ("BF16", (width,)),
        "conv.pointwise_conv2.weight": ("BF16", (width, width, 1)),
        "feed_forward1.down_proj.bias": ("BF16", (width,)),
        "feed_forward1.down_proj.weight": ("BF16", (width, intermediate)),
        "feed_forward1.gate_proj.bias": ("BF16", (intermediate,)),
        "feed_forward1.gate_proj.weight": ("BF16", (intermediate, width)),
        "feed_forward1.up_proj.bias": ("BF16", (intermediate,)),
        "feed_forward1.up_proj.weight": ("BF16", (intermediate, width)),
        "feed_forward2.down_proj.bias": ("BF16", (width,)),
        "feed_forward2.down_proj.weight": ("BF16", (width, intermediate)),
        "feed_forward2.gate_proj.bias": ("BF16", (intermediate,)),
        "feed_forward2.gate_proj.weight": ("BF16", (intermediate, width)),
        "feed_forward2.up_proj.bias": ("BF16", (intermediate,)),
        "feed_forward2.up_proj.weight": ("BF16", (intermediate, width)),
        "norm_conv.weight": ("BF16", (width,)),
        "norm_feed_forward1.weight": ("BF16", (width,)),
        "norm_feed_forward2.weight": ("BF16", (width,)),
        "norm_self_att.weight": ("BF16", (width,)),
        "self_attn.k_norm.weight": ("BF16", (head,)),
        "self_attn.linear_k.weight": ("BF16", (width, width)),
        "self_attn.linear_out.bias": ("BF16", (width,)),
        "self_attn.linear_out.weight": ("BF16", (width, width)),
        "self_attn.linear_q.weight": ("BF16", (width, width)),
        "self_attn.linear_v.weight": ("BF16", (width, width)),
        "self_attn.q_norm.weight": ("BF16", (head,)),
    }


def _decoder_shapes() -> dict[str, tuple[str, tuple[int, ...]]]:
    full = (1024, 1024)
    return {
        "cross_attention.k_norm.weight": ("BF16", (128,)),
        "cross_attention.k_proj.weight": ("BF16", full),
        "cross_attention.o_proj.weight": ("BF16", full),
        "cross_attention.q_norm.weight": ("BF16", (128,)),
        "cross_attention.q_proj.weight": ("BF16", full),
        "cross_attention.v_proj.weight": ("BF16", full),
        "cross_norm.weight": ("BF16", (1024,)),
        "ffn.down_proj.weight": ("BF16", (1024, 3072)),
        "ffn.gate_proj.weight": ("BF16", (3072, 1024)),
        "ffn.up_proj.weight": ("BF16", (3072, 1024)),
        "ffn_norm.weight": ("BF16", (1024,)),
        "self_attention.k_norm.weight": ("BF16", (128,)),
        "self_attention.k_proj.weight": ("BF16", (512, 1024)),
        "self_attention.o_proj.weight": ("BF16", full),
        "self_attention.q_norm.weight": ("BF16", (128,)),
        "self_attention.q_proj.weight": ("BF16", full),
        "self_attention.v_proj.weight": ("BF16", (512, 1024)),
        "self_norm.weight": ("BF16", (1024,)),
    }


def expected_tensors(variant: dict[str, Any]) -> dict[str, tuple[str, tuple[int, ...]]]:
    width = int(variant["encoder_width"])
    intermediate = int(variant["encoder_intermediate_width"])
    result: dict[str, tuple[str, tuple[int, ...]]] = {}
    for layer in range(int(variant["encoder_layers"])):
        for suffix, spec in _encoder_shapes(width, intermediate).items():
            result[f"encoder.layers.{layer}.{suffix}"] = spec
    for layer in range(int(variant["decoder_layers"])):
        for suffix, spec in _decoder_shapes().items():
            result[f"transf_decoder._decoder.layers.{layer}.{suffix}"] = spec
    for block in range(4):
        prefix = f"aux_ctc.boundary_head.blocks.{block}"
        result.update({
            f"{prefix}.conv.bias": ("BF16", (256,)),
            f"{prefix}.conv.weight": ("BF16", (256, 256, 5)),
            f"{prefix}.norm.bias": ("BF16", (256,)),
            f"{prefix}.norm.weight": ("BF16", (256,)),
            f"{prefix}.pw.bias": ("BF16", (256,)),
            f"{prefix}.pw.weight": ("BF16", (256, 256, 1)),
        })
    result.update({
        "aux_ctc.boundary_head.enc_proj.bias": ("BF16", (256,)),
        "aux_ctc.boundary_head.enc_proj.weight": ("BF16", (256, width)),
        "aux_ctc.boundary_head.mel_proj.bias": ("BF16", (256,)),
        "aux_ctc.boundary_head.mel_proj.weight": ("BF16", (256, 128, 5)),
        "aux_ctc.boundary_head.out.bias": ("BF16", (2,)),
        "aux_ctc.boundary_head.out.weight": ("BF16", (2, 256, 1)),
        "aux_ctc.boundary_head.sub": ("BF16", (8, 256)),
        "aux_ctc.heads.8.net.1.bias": ("BF16", (14965,)),
        "aux_ctc.heads.8.net.1.weight": ("BF16", (14965, width, 1)),
        "encoder.final_norm.weight": ("BF16", (width,)),
        "encoder.pre_encode.conv.0.bias": ("BF16", (256,)),
        "encoder.pre_encode.conv.0.weight": ("BF16", (256, 1, 3, 3)),
        "encoder.pre_encode.conv.2.bias": ("BF16", (256,)),
        "encoder.pre_encode.conv.2.weight": ("BF16", (256, 1, 3, 3)),
        "encoder.pre_encode.conv.3.bias": ("BF16", (256,)),
        "encoder.pre_encode.conv.3.weight": ("BF16", (256, 256, 1, 1)),
        "encoder.pre_encode.conv.5.bias": ("BF16", (256,)),
        "encoder.pre_encode.conv.5.weight": ("BF16", (256, 1, 3, 3)),
        "encoder.pre_encode.conv.6.bias": ("BF16", (256,)),
        "encoder.pre_encode.conv.6.weight": ("BF16", (256, 256, 1, 1)),
        "encoder.pre_encode.out.bias": ("BF16", (width,)),
        "encoder.pre_encode.out.weight": ("BF16", (width, 4096)),
        "preprocessor.featurizer.fb": ("BF16", (1, 128, 257)),
        "preprocessor.featurizer.window": ("BF16", (400,)),
        "transf_decoder._decoder.embedding.token_embedding.weight": ("BF16", (16384, 1024)),
        "transf_decoder._decoder.encoder_bridge.weight": ("BF16", (1024, width)),
        "transf_decoder._decoder.final_norm.weight": ("BF16", (1024,)),
    })
    return result


def validate_tensors(tensors: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    expected = expected_tensors(variant)
    missing = sorted(expected.keys() - tensors.keys())
    unexpected = sorted(tensors.keys() - expected.keys())
    if missing or unexpected:
        raise ValueError(f"tensor inventory mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    dtype_counts: Counter[str] = Counter()
    payload_bytes = 0
    intervals: list[tuple[int, int, str]] = []
    for name, (expected_dtype, expected_shape) in expected.items():
        record = tensors[name]
        if not isinstance(record, dict):
            raise ValueError(f"tensor {name}: expected metadata object")
        _require_equal(record.get("dtype"), expected_dtype, f"tensor {name}.dtype")
        shape = tuple(record.get("shape") or [])
        _require_equal(shape, expected_shape, f"tensor {name}.shape")
        offsets = record.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(type(x) is int for x in offsets):
            raise ValueError(f"tensor {name}.data_offsets: expected two integers")
        begin, end = offsets
        elements = math.prod(expected_shape)
        item_size = 2 if expected_dtype == "BF16" else 8
        _require_equal(end - begin, elements * item_size, f"tensor {name}.data_offsets size")
        if begin < 0 or end < begin:
            raise ValueError(f"tensor {name}.data_offsets: invalid interval {offsets}")
        intervals.append((begin, end, name))
        dtype_counts[expected_dtype] += 1
        payload_bytes += end - begin
    intervals.sort()
    cursor = 0
    for begin, end, name in intervals:
        if begin != cursor:
            raise ValueError(f"tensor {name}.data_offsets: expected contiguous offset {cursor}, got {begin}")
        cursor = end
    _require_equal(len(tensors), variant["tensor_count"], "tensor_count")
    _require_equal(dtype_counts["BF16"], variant["bf16_tensor_count"], "bf16_tensor_count")
    _require_equal(dtype_counts["I64"], variant["i64_tensor_count"], "i64_tensor_count")
    _require_equal(sum(end - begin for begin, end, name in intervals if expected[name][0] == "BF16"), variant["bf16_payload_bytes"], "bf16_payload_bytes")
    return {"tensor_count": len(tensors), "dtype_counts": dict(sorted(dtype_counts.items())), "payload_bytes": payload_bytes}


def read_safetensors_header(path: Path, variant: dict[str, Any]) -> tuple[dict[str, Any], str, int]:
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors prefix")
        header_bytes = struct.unpack("<Q", prefix)[0]
        _require_equal(header_bytes, variant["safetensors_header_bytes"], f"{path}: header length")
        raw = stream.read(header_bytes)
        if len(raw) != header_bytes:
            raise ValueError(f"{path}: truncated safetensors header")
    digest = sha256_bytes(raw)
    _require_equal(digest, variant["safetensors_header_sha256"], f"{path}: header sha256")
    header = load_unique_json_bytes(raw, str(path))
    _require_equal(header.pop("__metadata__", None), {"residual_stream_scale": "64"}, f"{path}: metadata")
    return header, digest, header_bytes


def inspect(model_dir: Path, variant_name: str, *, hash_model: bool = False) -> dict[str, Any]:
    inventory = read_inventory()
    variants = inventory["variants"]
    if variant_name not in variants:
        raise ValueError(f"unknown variant {variant_name!r}; choose one of {sorted(variants)}")
    variant = variants[variant_name]
    required_hashes = {"config.json": variant["config_sha256"], **inventory["shared_files"]}
    identities: dict[str, dict[str, Any]] = {}
    for relative, expected_hash in required_hashes.items():
        path = model_dir / relative
        if not path.is_file():
            raise ValueError(f"missing required model file: {path}")
        digest = sha256_file(path)
        _require_equal(digest, expected_hash, f"{path}: sha256")
        identities[relative] = {"sha256": digest, "bytes": path.stat().st_size}
    config = load_unique_json_bytes((model_dir / "config.json").read_bytes(), str(model_dir / "config.json"))
    processor = load_unique_json_bytes((model_dir / "processor_config.json").read_bytes(), str(model_dir / "processor_config.json"))
    validate_config(config, variant)
    validate_processor(processor)
    model_path = model_dir / "model.safetensors"
    if not model_path.is_file():
        raise ValueError(f"missing required model file: {model_path}")
    _require_equal(model_path.stat().st_size, variant["model_file_bytes"], f"{model_path}: file size")
    tensors, header_digest, header_bytes = read_safetensors_header(model_path, variant)
    summary = validate_tensors(tensors, variant)
    identities["model.safetensors"] = {
        "bytes": model_path.stat().st_size,
        "header_bytes": header_bytes,
        "header_sha256": header_digest,
        "sha256": sha256_file(model_path) if hash_model else None,
    }
    return {
        "schema": "cke.cohere_asr_v2.intake_report.v1",
        "status": "pass",
        "variant": variant_name,
        "repository": variant["repository"],
        "revision": variant["revision"],
        "files": identities,
        "tensors": summary,
        "scope": "Strict source intake only; this report does not establish executable CKE inference.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--hash-model", action="store_true", help="Hash the full 0.9/4.3 GB model file")
    args = parser.parse_args()
    try:
        report = inspect(args.model_dir, args.variant, hash_model=args.hash_model)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        report = {
            "schema": "cke.cohere_asr_v2.intake_report.v1",
            "status": "fail",
            "variant": args.variant,
            "error": str(exc),
        }
        status = 1
    else:
        status = 0
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(args.output)
    print(encoded, end="")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
