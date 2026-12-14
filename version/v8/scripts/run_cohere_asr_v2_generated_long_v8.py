#!/usr/bin/env python3
"""Run generated Cohere ASR v2 over contiguous quiet-boundary WAV chunks."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import ctypes
import io
import json
import resource
import time
import wave
from pathlib import Path

import numpy as np

from run_cohere_asr_v2_generated_e2e_v8 import F32P, I32P, U8P, _bind, provenance
from run_cohere_asr_v2_long_audio_v8 import split_audio_energy
from run_cohere_asr_v2_nano_e2e_v8 import (
    build_prompt_ids, decode_token_ids, normalize_language_argument, word_boundary_logits,
)
from compare_audio_transcription_quality_v8 import word_error_rate
from cohere_asr_v2_alignment_v8 import AlignmentTokenizer, align_words
from xray_cohere_asr_v2_encoder_v8 import BumpWeights, Kernels


def wav_chunks(stream, sample_rate, max_seconds, search_seconds):
    """Use bounded lookahead and preserve each original PCM sample."""
    if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (
        1, 2, sample_rate,
    ):
        raise ValueError(f"expected mono PCM16 WAV at {sample_rate} Hz")
    total = stream.getnframes()
    limit = round(sample_rate * max_seconds)
    if not total or limit <= 0:
        raise ValueError("empty WAV or invalid chunk limit")
    start = 0
    while start < total:
        stream.setpos(start)
        count = min(limit + 1, total - start)
        payload = stream.readframes(count)
        if len(payload) != count * 2:
            raise ValueError(f"truncated WAV at sample {start}")
        if count > limit:
            window = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768
            count = split_audio_energy(
                window, sample_rate=sample_rate, max_seconds=max_seconds,
                boundary_context_seconds=search_seconds,
            )[0][1]
        output = io.BytesIO()
        with wave.open(output, "wb") as chunk:
            chunk.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            chunk.writeframes(payload[: count * 2])
        yield start, start + count, output.getvalue()
        start += count


def _check(stage, status):
    if status != 0:
        raise RuntimeError(f"{stage} failed with status {status}")


def compare_reference(report, reference, eos):
    if (
        report["audio"]["sha256"] != reference["audio"]["sha256"]
        or report["request"]["language"] != reference["request"]["language"]
        or report["request"]["transcript_mode"] != reference["request"]["transcript_mode"]
    ):
        raise ValueError("reference audio or transcription request differs")
    sequences = reference["generated_token_ids"]
    if len(sequences) != len(report["chunks"]):
        raise ValueError("reference chunk count differs")
    prompt = report["request"]["prompt_ids"]
    divergences = []
    for index, (row, expected) in enumerate(zip(report["chunks"], sequences)):
        if expected[:len(prompt)] != prompt or eos not in expected[len(prompt):]:
            raise ValueError(f"reference chunk {index} lacks the expected prompt or EOS")
        expected = expected[:expected.index(eos, len(prompt)) + 1]
        actual = row["token_ids"]
        if actual != expected:
            common = min(len(actual), len(expected))
            first = next((i for i in range(common) if actual[i] != expected[i]), common)
            divergences.append({"chunk": index, "first_token": first,
                                "actual_count": len(actual), "expected_count": len(expected)})
    reference_text = reference["transcript"]
    if isinstance(reference_text, list) and all(isinstance(text, str) for text in reference_text):
        reference_text = " ".join(reference_text)
    if not isinstance(reference_text, str):
        raise ValueError("reference report has no supported transcript")
    return {"exact_chunks": len(sequences) - len(divergences),
            "divergences": divergences,
            "transcript_agreement": word_error_rate(reference_text, report["transcript"]),
            "source": "official_model_output"}


@contextmanager
def open_runtime(runtime, weights):
    """Own the generated globals exclusively until the last recording finishes."""
    maps = runtime / "weights_manifest.map"
    library = ctypes.CDLL(str(runtime / "libmodel.so"))
    loaded = provenance._verify_loaded_libraries(library, runtime, {
        "model_library": "ck_model_run_audio_decoder",
        "engine_library": "audio_transformer_decoder_block_pytorch_bf16_storage_workspace",
        "tokenizer_library": "ck_tokenizer_create",
    })
    _bind(library)
    # Generated globals belong to a loaded library instance. This harness
    # owns that instance exclusively until ck_model_free.
    _check("initialization", library.ck_model_init_with_manifest(
        str(weights.resolve()).encode(), str(maps.resolve()).encode(),
    ))
    try:
        yield library, loaded
    finally:
        library.ck_model_free()


def transcribe(args, report, *, resident=None):
    runtime = args.runtime_dir.resolve()
    weights = args.weights or runtime / "weights.bump"
    maps = runtime / "weights_manifest.map"
    config = json.loads((runtime / "manifest.json").read_text())["config"]
    sample_rate = int(config["audio_sample_rate"])
    hop = int(config["audio_hop_length"])
    eos = int(config["eos_token_id"])
    prompt = build_prompt_ids(
        runtime, normalize_language_argument(args.language), args.transcript_mode,
    ).astype(np.int32)
    started = time.perf_counter()
    context = open_runtime(runtime, weights) if resident is None else nullcontext(resident)
    with context as (library, loaded):
        report["timing"]["init_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        feature_capacity = int(config["audio_feature_frames"])
        frame_capacity = library.ck_model_audio_encoder_frame_capacity()
        capacity = library.ck_model_audio_decoder_token_capacity()
        vocab_size = library.ck_model_audio_decoder_vocab_size()
        if not 0 < len(prompt) < capacity or not 0 <= eos < vocab_size:
            raise ValueError("invalid decoder prompt, EOS or capacity")
        features = np.empty((feature_capacity, int(config["audio_feature_channels"])), np.float32)
        encoder = np.empty((frame_capacity, library.ck_model_audio_encoder_output_dim()), np.float32)
        run_encoder = library.ck_model_run_audio_encoder
        encoder_taps = ()
        if args.word_timestamps:
            tapped = library.ck_model_run_audio_encoder_alignment
            tapped.argtypes = run_encoder.argtypes + [F32P, F32P, ctypes.c_size_t]
            tapped.restype = ctypes.c_int
            run_encoder = tapped
            tap_shape = (frame_capacity, int(config["hidden_size"]))
            timestamp_tap, boundary_tap = (np.empty(tap_shape, np.float32) for _ in range(2))
            encoder_taps = (timestamp_tap.ctypes.data_as(F32P),
                            boundary_tap.ctypes.data_as(F32P), timestamp_tap.size)
            alignment_weights = BumpWeights(runtime, weights_path=weights)
            kernels = Kernels(loaded["engine_library"], loaded["engine_library"])
            alignment_tokenizer = AlignmentTokenizer(args.alignment_tokenizer_dir or weights.parent)
            alignment_prefix = f"aux_ctc.heads.{config['audio_word_timestamp_layer']}.net.1"
        run_decoder = library.ck_model_run_audio_decoder
        if args.last_logits:
            run_decoder = library.ck_model_run_audio_decoder_last
            run_decoder.argtypes = library.ck_model_run_audio_decoder.argtypes
            run_decoder.restype = ctypes.c_int
        if args.kv_cache:
            cache_size = library.ck_model_audio_decoder_cache_bytes
            cache_size.restype = ctypes.c_size_t
            cache = np.zeros(cache_size(), np.uint8)
            cache_ptr = ctypes.c_void_p(cache.ctypes.data)
            prefill = library.ck_model_audio_decoder_cached_prefill
            prefill.argtypes = [ctypes.c_void_p, ctypes.c_size_t, I32P, ctypes.c_int,
                                F32P, ctypes.c_int, F32P, ctypes.c_void_p, ctypes.c_size_t]
            prefill.restype = ctypes.c_int
            step = library.ck_model_audio_decoder_cached_step
            step.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, F32P,
                             ctypes.c_void_p, ctypes.c_size_t]
            step.restype = ctypes.c_int
            report["decoder_cache_bytes"] = cache.nbytes
            report["timing"]["decoder_prefill_seconds"] = 0.0
            report["timing"]["decoder_append_seconds"] = 0.0
            if args.check_cache_isolation:
                probe = np.zeros_like(cache)
                probe_ptr = ctypes.c_void_p(probe.ctypes.data)
                probe_logits = np.empty(vocab_size, np.float32)
                probe_output = probe_logits.ctypes.data_as(F32P)
                probe_prompt = prompt.copy()
                probe_prompt[-1] = (int(probe_prompt[-1]) + 1) % vocab_size
                probe_tokens = probe_prompt.ctypes.data_as(I32P)
                uncached = library.ck_model_run_audio_decoder_last
                uncached.argtypes = library.ck_model_run_audio_decoder.argtypes
                uncached.restype = ctypes.c_int
                report["cache_logit_probe"] = {"rows": 0, "exact_rows": 0, "max_abs": 0.0}
        logits = np.empty((1 if args.last_logits or args.kv_cache else capacity, vocab_size), np.float32)
        tokens = np.empty(capacity, np.int32)
        encoder_bytes = library.ck_model_audio_encoder_workspace_bytes(feature_capacity, frame_capacity)
        decoder_bytes = library.ck_model_audio_decoder_workspace_bytes(capacity, frame_capacity)
        if not encoder_bytes or not decoder_bytes:
            raise RuntimeError("invalid generated scratch requirement")
        scratch_size = max(encoder_bytes, decoder_bytes)
        scratch_storage = np.empty(scratch_size + 63, np.uint8)
        padding = (-scratch_storage.ctypes.data) % 64
        scratch = scratch_storage[padding:padding + scratch_size]
        scratch_ptr = ctypes.c_void_p(scratch.ctypes.data)
        report["workspace_bytes"] = scratch.nbytes
        report["request"] = {"prompt_ids": prompt.tolist(), "decoder_capacity": capacity,
                             "language": args.language, "transcript_mode": args.transcript_mode,
                             "last_logits": args.last_logits or args.kv_cache, "kv_cache": args.kv_cache}
        with wave.open(args.audio if isinstance(args.audio, io.BytesIO) else str(args.audio), "rb") as stream:
            report["audio_samples"] = stream.getnframes()
            for start, end, data in wav_chunks(
                stream, sample_rate, config["audio_max_clip_seconds"],
                config["audio_quiet_boundary_search_seconds"],
            ):
                row = {"sample_span": [start, end], "timing": {}}
                report["chunks"].append(row)
                timings = row["timing"]
                wav = np.frombuffer(data, dtype=np.uint8)
                info = provenance.CKAudioWavInfo()
                feature_frames, encoder_frames = ctypes.c_int(), ctypes.c_int()
                stage = time.perf_counter()
                _check("frontend", library.ck_model_prepare_audio_wav_features(
                    wav.ctypes.data_as(U8P), wav.size, features.ctypes.data_as(F32P),
                    feature_capacity, ctypes.byref(feature_frames), ctypes.byref(info),
                ))
                timings["frontend_seconds"] = time.perf_counter() - stage
                live_frames = info.frames // hop
                if (info.frames != end - start or feature_frames.value != live_frames + 1):
                    raise RuntimeError("generated frontend returned inconsistent frame counts")
                stage = time.perf_counter()
                _check("encoder", run_encoder(
                    features.ctypes.data_as(F32P), feature_frames.value, live_frames,
                    encoder.ctypes.data_as(F32P), frame_capacity, ctypes.byref(encoder_frames),
                    scratch_ptr, scratch.nbytes, *encoder_taps,
                ))
                timings["encoder_seconds"] = time.perf_counter() - stage
                if (not 0 < encoder_frames.value <= frame_capacity or
                        not np.isfinite(encoder[:encoder_frames.value]).all()):
                    raise RuntimeError("invalid generated encoder output")
                tokens[:len(prompt)] = prompt
                stage = time.perf_counter()
                for count in range(len(prompt), capacity):
                    if args.kv_cache:
                        destination = logits.ctypes.data_as(F32P)
                        decoder_started = time.perf_counter()
                        if count == len(prompt):
                            status = prefill(cache_ptr, cache.nbytes,
                                tokens.ctypes.data_as(I32P), count,
                                encoder.ctypes.data_as(F32P), encoder_frames.value,
                                destination, scratch_ptr, scratch.nbytes)
                            report["timing"]["decoder_prefill_seconds"] += time.perf_counter() - decoder_started
                            if args.check_cache_isolation:
                                _check("isolated prefill", prefill(
                                    probe_ptr, probe.nbytes, probe_tokens, len(probe_prompt),
                                    encoder.ctypes.data_as(F32P), encoder_frames.value,
                                    probe_output, scratch_ptr, scratch.nbytes))
                                if step(probe_ptr, probe.nbytes - 1, eos, probe_output,
                                        scratch_ptr, scratch.nbytes) == 0:
                                    raise RuntimeError("decoder accepted undersized cache")
                                _check("isolated append", step(
                                    probe_ptr, probe.nbytes, eos, probe_output,
                                    scratch_ptr, scratch.nbytes))
                        else:
                            status = step(cache_ptr, cache.nbytes, int(tokens[count - 1]),
                                          destination, scratch_ptr, scratch.nbytes)
                            report["timing"]["decoder_append_seconds"] += time.perf_counter() - decoder_started
                    else:
                        status = run_decoder(
                            tokens.ctypes.data_as(I32P), count,
                            encoder.ctypes.data_as(F32P), encoder_frames.value,
                            logits.ctypes.data_as(F32P), logits.shape[0], scratch_ptr, scratch.nbytes,
                        )
                    _check("decoder", status)
                    last = logits[0 if args.last_logits or args.kv_cache else count - 1]
                    if not np.isfinite(last).all():
                        raise RuntimeError("nonfinite generated decoder logits")
                    if args.check_cache_isolation:
                        _check("uncached comparison", uncached(
                            tokens.ctypes.data_as(I32P), count,
                            encoder.ctypes.data_as(F32P), encoder_frames.value,
                            probe_output, 1, scratch_ptr, scratch.nbytes))
                        if not np.isfinite(probe_logits).all():
                            raise RuntimeError("nonfinite uncached decoder logits")
                        metrics = report["cache_logit_probe"]
                        metrics["rows"] += 1
                        metrics["exact_rows"] += int(np.array_equal(
                            last.view(np.uint32), probe_logits.view(np.uint32)))
                        metrics["max_abs"] = max(
                            metrics["max_abs"], float(np.max(np.abs(last - probe_logits))))
                    tokens[count] = np.argmax(last)
                    if tokens[count] == eos:
                        break
                timings["decoder_seconds"] = time.perf_counter() - stage
                row["eos_reached"] = bool(tokens[count] == eos)
                row["token_ids"] = tokens[:count + 1].tolist()
                row["text"] = decode_token_ids(runtime / "tokenizer.json", row["token_ids"][len(prompt):])
                print(f"chunk {len(report['chunks'])}: {start}:{end} "
                      f"tokens={count + 1} eos={row['eos_reached']}", flush=True)
                if not row["eos_reached"]:
                    raise RuntimeError("generated decoder exhausted its chunk token capacity")
                if args.word_timestamps:
                    stage = time.perf_counter()
                    prefix_weight = alignment_weights.get(alignment_prefix + ".weight")
                    active = encoder_frames.value
                    timestamp_logits = kernels.gemm_f32(
                        timestamp_tap[:active], prefix_weight.reshape(prefix_weight.shape[0], -1),
                        alignment_weights.get(alignment_prefix + ".bias"),
                    )
                    feature_tensor = features[:feature_frames.value]
                    mask = np.arange(feature_frames.value) < live_frames
                    boundary_logits = word_boundary_logits(
                        kernels, alignment_weights, boundary_tap[:active], feature_tensor, mask,
                    )
                    if not np.isfinite(timestamp_logits).all() or not np.isfinite(boundary_logits).all():
                        raise RuntimeError("nonfinite alignment logits")
                    alignment = align_words(
                        row["text"], timestamp_logits, boundary_logits, live_frames,
                        alignment_tokenizer, language=normalize_language_argument(args.language),
                        subsampling_factor=int(config["audio_subsampling_factor"]),
                        hop_seconds=hop / sample_rate,
                    )
                    for word in alignment["chunks"]:
                        left, right = word["timestamp"]
                        if not 0 <= left <= right <= (end - start) / sample_rate:
                            raise RuntimeError("word timestamp outside its source chunk")
                        word["timestamp"] = [start / sample_rate + left, start / sample_rate + right]
                    row["alignment"] = alignment
                    timings["alignment_seconds"] = time.perf_counter() - stage
        report["transcript"] = " ".join(
            row["text"].strip() for row in report["chunks"] if row["text"].strip()
        )
        report["timing"]["wall_seconds"] = time.perf_counter() - started
        report["timing"]["audio_seconds"] = report["audio_samples"] / sample_rate
        report["real_time_factor"] = report["timing"]["wall_seconds"] / report["timing"]["audio_seconds"]
        report["covered_samples"] = report["chunks"][-1]["sample_span"][1]
        if report["covered_samples"] != report["audio_samples"]:
            raise RuntimeError("incomplete source coverage")
        if args.word_timestamps:
            report["words"] = [word for row in report["chunks"]
                               for word in row["alignment"]["chunks"]]
            report["timestamp_checks"] = {
                "all_chunks_aligned": all(row["alignment"]["alignment_error"] is None
                                          for row in report["chunks"]),
                "monotonic": all(left["timestamp"][1] <= right["timestamp"][0]
                                 for left, right in zip(report["words"], report["words"][1:])),
            }
    if resident is not None:
        # HTTP workers verify libraries once. Avoid hashing gigabytes per clip.
        return
    report["runtime"] = {
        name: provenance._identity(path)
        for name, path in {**loaded, "weights": weights, "manifest_map": maps,
                           "generated_c": runtime / "model_v8.c"}.items()
    }
    report["audio"] = provenance._identity(args.audio)
    if args.check_cache_isolation:
        report["cache_isolation_probe"] = "interleaved_distinct_prompt_and_undersize_rejection"
    if args.reference_report:
        reference = json.loads(args.reference_report.read_text(encoding="utf-8"))
        report["reference_parity"] = compare_reference(report, reference, eos)
        report["reference_parity"]["identity"] = provenance._identity(args.reference_report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", required=True, type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--reference-report", type=Path)
    parser.add_argument("--max-reference-word-edits", type=int)
    parser.add_argument("--word-timestamps", action="store_true")
    parser.add_argument("--last-logits", action="store_true")
    parser.add_argument("--kv-cache", action="store_true")
    parser.add_argument("--check-cache-isolation", action="store_true")
    parser.add_argument("--summary-only", action="store_true",
                        help="Omit private transcripts, tokens, paths, and word timestamps")
    parser.add_argument("--alignment-tokenizer-dir", type=Path)
    parser.add_argument("--baseline-report", type=Path,
                        help="Require exact chunk and token agreement with a generated replay")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--language", default="en")
    parser.add_argument("--transcript-mode", default="verbatim")
    args = parser.parse_args()
    if args.check_cache_isolation and (not args.kv_cache or not args.baseline_report):
        parser.error("--check-cache-isolation requires --kv-cache and --baseline-report")
    if args.max_reference_word_edits is not None and (
        not args.reference_report or args.max_reference_word_edits < 0
    ):
        parser.error("--max-reference-word-edits requires a reference and a nonnegative limit")
    report = {"schema": "cke.cohere_asr_v2.generated_long_audio.v1",
              "status": "error", "timing": {}, "chunks": []}
    try:
        transcribe(args, report)
        report["status"] = "pass"
        if args.baseline_report:
            baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
            if (baseline.get("status") != "pass" or baseline["audio"]["sha256"] !=
                    report["audio"]["sha256"] or
                    any(baseline["request"][key] != report["request"][key]
                        for key in ("prompt_ids", "language", "transcript_mode"))):
                raise ValueError("baseline lacks passing evidence for this audio and request")
            fields = ("sample_span", "token_ids")
            report["baseline_exact"] = (
                [tuple(row[key] for key in fields) for row in baseline["chunks"]] ==
                [tuple(row[key] for key in fields) for row in report["chunks"]]
            )
            if not report["baseline_exact"]:
                report["status"] = "mismatch"
        if parity := report.get("reference_parity"):
            limit = args.max_reference_word_edits
            parity["allowed_word_edits"] = limit
            mismatch = (bool(parity["divergences"]) if limit is None else
                        parity["transcript_agreement"]["word_errors"] > limit)
            if mismatch:
                report["status"] = "mismatch"
        if not all(report.get("timestamp_checks", {}).values()):
            report["status"] = "mismatch"
    except (AttributeError, OSError, ValueError, KeyError, RuntimeError, wave.Error) as error:
        report["error"] = str(error)
        print(f"generated long audio: {error}", flush=True)
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if args.summary_only:
        report.pop("transcript", None)
        report.pop("words", None)
        if "error" in report:
            report["error"] = "generated long audio failed; consult local runtime logs"
        report.get("audio", {}).pop("path", None)
        report.get("reference_parity", {}).get("identity", {}).pop("path", None)
        for identity in report.get("runtime", {}).values():
            identity.pop("path", None)
        for row in report["chunks"]:
            for key in ("text", "token_ids", "alignment"):
                row.pop(key, None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    return int(report["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
