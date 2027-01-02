from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
FLOAT_P = ctypes.POINTER(ctypes.c_float)
UINT8_P = ctypes.POINTER(ctypes.c_uint8)


def load_e2e_runner():
    scripts = ROOT / "version/v8/scripts"
    sys.path.insert(0, str(scripts))
    try:
        path = scripts / "run_cohere_asr_v2_nano_e2e_v8.py"
        spec = importlib.util.spec_from_file_location("run_cohere_asr_v2_nano_e2e_v8", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


def load_multilingual_certifier():
    scripts = ROOT / "version/v8/scripts"
    sys.path.insert(0, str(scripts))
    try:
        path = scripts / "certify_cohere_asr_v2_multilingual_v8.py"
        spec = importlib.util.spec_from_file_location(
            "certify_cohere_asr_v2_multilingual_v8", path
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


def load_concurrent_certifier():
    scripts = ROOT / "version/v8/scripts"
    sys.path.insert(0, str(scripts))
    try:
        path = scripts / "certify_cohere_asr_v2_concurrent_sessions_v8.py"
        spec = importlib.util.spec_from_file_location(
            "certify_cohere_asr_v2_concurrent_sessions_v8", path
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


FRONTEND_FLAGS = [["-fno-tree-vectorize"]]
CPU_INFO = Path("/proc/cpuinfo")
if CPU_INFO.exists() and {"avx2", "fma"} <= set(CPU_INFO.read_text().split()):
    FRONTEND_FLAGS.append(["-mavx2", "-mfma"])


@pytest.fixture(scope="module", params=FRONTEND_FLAGS)
def frontend_kernels(request):
    with tempfile.TemporaryDirectory(prefix="cke-cohere-asr-v2-frontend-") as directory:
        library_path = Path(directory) / "libcohere_frontend.so"
        stubs_path = Path(directory) / "unreached_audio_dependencies.c"
        stubs_path.write_text(
            """
void gemm_nt_f32_llama_production_parallel_dispatch(
    const float *a, const float *b, const float *bias, float *c,
    int m, int n, int k) {(void)a;(void)b;(void)bias;(void)c;(void)m;(void)n;(void)k;}
void layernorm_naive_serial_matched_precision(
    const float *input, const float *gamma, const float *beta, float *output,
    float *mean, float *rstd, int tokens, int width, float eps) {
    (void)input;(void)gamma;(void)beta;(void)output;(void)mean;(void)rstd;
    (void)tokens;(void)width;(void)eps;
}
void recurrent_silu_forward(const float *input, float *output, int rows, int width) {
    (void)input;(void)output;(void)rows;(void)width;
}
""",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "gcc", "-std=gnu11", "-O3", "-shared", "-fPIC",
                *request.param, "-ffp-contract=fast",
                "-I", str(ROOT / "include"),
                str(ROOT / "src/kernels/audio_kernels.c"),
                str(ROOT / "src/ckernel_strict.c"),
                str(ROOT / "src/ck_threadpool.c"),
                str(stubs_path),
                "-lm", "-lpthread", "-o", str(library_path),
            ],
            check=True,
        )
        library = ctypes.CDLL(str(library_path))
        randn = library.audio_torch_cpu_randn_f32
        randn.argtypes = [FLOAT_P, ctypes.c_int, ctypes.c_uint64]
        randn.restype = ctypes.c_int
        dither = library.audio_dither_pytorch_f32
        dither.argtypes = [FLOAT_P, FLOAT_P, FLOAT_P, ctypes.c_int, ctypes.c_float]
        dither.restype = ctypes.c_int
        group_norm = library.audio_masked_group_norm_channel_major_f32
        group_norm.argtypes = [
            FLOAT_P, UINT8_P, FLOAT_P, FLOAT_P, FLOAT_P,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        group_norm.restype = ctypes.c_int
        subframe = library.audio_subframe_expand_add_f32
        subframe.argtypes = [
            FLOAT_P, FLOAT_P, FLOAT_P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        subframe.restype = ctypes.c_int
        frame_mask = library.audio_apply_frame_mask_channel_major_f32
        frame_mask.argtypes = [
            FLOAT_P, UINT8_P, FLOAT_P, ctypes.c_int, ctypes.c_int,
        ]
        frame_mask.restype = ctypes.c_int
        yield randn, dither, group_norm, subframe, frame_mask, library


def test_torch_cpu_randn_matches_pinned_cohere_reference(frontend_kernels):
    randn, *_ = frontend_kernels
    output = np.empty(118_960, dtype=np.float32)
    assert randn(output.ctypes.data_as(FLOAT_P), output.size, output.size) == 0
    assert hashlib.sha256(output.tobytes()).hexdigest() == (
        "4035beb7ab31f1b4847184f4f2e22949592d78e4a4bd9b703522e4c6326921e9"
    )
    assert output[:32].view(np.uint32).tolist() == [
        3199061736, 1074670391, 3207792056, 1053447290,
        1050443559, 1032639938, 3211955945, 3185771943,
        1066849992, 3162850839, 1044743401, 3214508866,
        1056898323, 3204589958, 1072897377, 3219517820,
        3196294038, 1067061528, 3191136253, 1019869218,
        3189711108, 3203540535, 1059371825, 3199538464,
        3187921864, 1066418385, 1073775657, 1069232946,
        1053379878, 3199124818, 1064476757, 3212782728,
    ]


def test_dither_disables_fma_and_matches_pytorch_rounding(frontend_kernels):
    _, dither, *_ = frontend_kernels
    # Every row is a case where fused multiply-add differs by one ULP from
    # PyTorch's separately rounded multiply followed by add.
    input_bits = np.asarray(
        [0x39400000, 0x38C00000, 0x39900000, 0x39400000], dtype=np.uint32
    )
    noise_bits = np.asarray(
        [0xBF022986, 0xBFF55AE3, 0x3E49D05A, 0xBFE58022], dtype=np.uint32
    )
    expected_bits = np.asarray(
        [0x393AAB26, 0x3897CD10, 0x39910886, 0x392D3306], dtype=np.uint32
    )
    input_values = input_bits.view(np.float32)
    noise = noise_bits.view(np.float32)
    output = np.empty(4, dtype=np.float32)
    assert dither(
        input_values.ctypes.data_as(FLOAT_P),
        noise.ctypes.data_as(FLOAT_P),
        output.ctypes.data_as(FLOAT_P),
        output.size,
        ctypes.c_float(1e-5),
    ) == 0
    assert np.array_equal(output.view(np.uint32), expected_bits)


def test_frontend_random_and_dither_reject_invalid_contracts(frontend_kernels):
    randn, dither, *_ = frontend_kernels
    values = np.zeros(16, dtype=np.float32)
    assert randn(None, 16, 0) == -1
    assert randn(values.ctypes.data_as(FLOAT_P), 15, 15) == -2
    assert dither(None, None, None, 16, ctypes.c_float(1e-5)) == -1
    pointer = values.ctypes.data_as(FLOAT_P)
    assert dither(pointer, pointer, pointer, 16, ctypes.c_float(1e-5)) == -2


def test_frontend_random_and_dither_have_no_heap_calls():
    source = (ROOT / "src/kernels/audio_kernels.c").read_text(encoding="utf-8")
    for name in ("audio_torch_cpu_randn_f32", "audio_dither_pytorch_f32"):
        start = source.index(f"int {name}(")
        end = source.find("\nint ", start + 5)
        body = source[start : end if end >= 0 else len(source)]
        for call in ("malloc(", "calloc(", "realloc(", "free("):
            assert call not in body


def test_generated_frontend_uses_live_audio_extent_for_dither():
    scripts = ROOT / "version/v8/scripts"
    sys.path.insert(0, str(scripts))
    try:
        import codegen_v8
    finally:
        sys.path.remove(str(scripts))

    def op(function: str, args: list[tuple[str, str]]) -> dict[str, object]:
        return {
            "function": function,
            "args": [{"source": source, "expr": expression} for source, expression in args],
        }

    by_op = {
        "audio_wav_decode": op("decode", []),
        "audio_preemphasis": op("preemphasis", [("dim:frames", "560000")]),
        "audio_hann_window": op("hann", []),
        "audio_stft_tables": op("tables", []),
        "audio_stft": op("stft", [("dim:n_samples", "560000"), ("dim:n_frames", "3501")]),
        "audio_mel_filters": op("filters", []),
        "audio_log_mel": op("log_mel", [("dim:frames", "3501")]),
        "audio_feature_normalize": op("normalize", [("dim:frames", "3501"), ("output:output", "arena_output")]),
        "audio_torch_cpu_randn": op("randn", [("dim:frames", "560000"), ("dim:dither_seed", "560000")]),
        "audio_dither": op("dither", [("dim:frames", "560000")]),
    }
    generated = codegen_v8._emit_normalized_log_mel_entrypoint(
        by_op,
        {
            "audio_sample_rate": 16000,
            "audio_max_source_frames": 560000,
            "audio_hop_length": 160,
            "audio_feature_channels": 128,
        },
    )
    assert "randn(audio_source_frames, audio_source_frames)" in generated
    assert "dither(audio_source_frames)" in generated
    assert "preemphasis(audio_source_frames)" in generated


def test_generated_frontend_rejects_partial_dither_pair():
    source = (ROOT / "version/v8/scripts/codegen_v8.py").read_text(encoding="utf-8")
    assert "must declare both random-noise and " in source
    assert '"dither operations"' in source


def test_alignment_projection_kernels_match_numpy(frontend_kernels):
    _, _, group_norm, subframe, frame_mask, _ = frontend_kernels
    token_major = np.asarray([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
    embeddings = np.asarray([[0.25, 1.0], [-0.5, 2.0]], dtype=np.float32)
    expanded = np.empty((2, 5), dtype=np.float32)
    assert subframe(
        token_major.ctypes.data_as(FLOAT_P), embeddings.ctypes.data_as(FLOAT_P),
        expanded.ctypes.data_as(FLOAT_P), 2, 2, 2, 5,
    ) == 0
    expected_expanded = np.asarray(
        [[1.25, 0.5, 3.25, 2.5, 0.0], [-1.0, 0.0, 5.0, 6.0, 0.0]],
        dtype=np.float32,
    )
    assert np.array_equal(expanded, expected_expanded)

    mask = np.asarray([1, 1, 0, 1, 0], dtype=np.uint8)
    weight = np.asarray([1.5, -0.5], dtype=np.float32)
    bias = np.asarray([0.25, 2.0], dtype=np.float32)
    normalized = np.empty_like(expanded)
    assert group_norm(
        expanded.ctypes.data_as(FLOAT_P), mask.ctypes.data_as(UINT8_P),
        weight.ctypes.data_as(FLOAT_P), bias.ctypes.data_as(FLOAT_P),
        normalized.ctypes.data_as(FLOAT_P), 2, 5, ctypes.c_float(1e-5),
    ) == 0
    valid = expanded[:, mask.astype(bool)].reshape(-1)
    expected = np.zeros_like(expanded)
    mean = np.float32(valid.sum(dtype=np.float32) / np.float32(valid.size))
    variance = np.float32(
        np.square(valid - mean, dtype=np.float32).sum(dtype=np.float32)
        / np.float32(valid.size)
    )
    inverse = np.float32(1.0) / np.sqrt(
        np.float32(variance + np.float32(1e-5)), dtype=np.float32
    )
    for channel in range(2):
        expected[channel, mask.astype(bool)] = (
            (expanded[channel, mask.astype(bool)] - mean) * inverse * weight[channel]
            + bias[channel]
        )
    assert np.allclose(normalized, expected, rtol=0.0, atol=3e-7)

    masked = np.empty_like(expanded)
    assert frame_mask(
        expanded.ctypes.data_as(FLOAT_P), mask.ctypes.data_as(UINT8_P),
        masked.ctypes.data_as(FLOAT_P), 2, 5,
    ) == 0
    assert np.array_equal(masked, np.where(mask[None, :], expanded, 0.0))


def test_alignment_kernels_reject_invalid_contracts(frontend_kernels):
    _, _, group_norm, subframe, frame_mask, _ = frontend_kernels
    values = np.ones((2, 4), dtype=np.float32)
    mask = np.ones(4, dtype=np.uint8)
    pointer = values.ctypes.data_as(FLOAT_P)
    mask_pointer = mask.ctypes.data_as(UINT8_P)
    assert group_norm(None, mask_pointer, pointer, pointer, pointer, 2, 4, 1e-5) == -1
    assert group_norm(pointer, mask_pointer, pointer, pointer, pointer, 2, 4, 1e-5) == -2
    mask.fill(0)
    output = np.empty_like(values)
    assert group_norm(
        pointer, mask_pointer, pointer, pointer, output.ctypes.data_as(FLOAT_P),
        2, 4, 1e-5,
    ) == -3
    assert subframe(None, pointer, pointer, 1, 2, 2, 2) == -1
    assert subframe(pointer, pointer, pointer, 0, 2, 2, 2) == -2
    assert frame_mask(None, mask_pointer, pointer, 2, 4) == -1
    assert frame_mask(pointer, mask_pointer, pointer, 0, 4) == -2


def test_alignment_kernels_have_no_heap_calls():
    source = (ROOT / "src/kernels/audio_kernels.c").read_text(encoding="utf-8")
    names = (
        "audio_masked_group_norm_channel_major_f32",
        "audio_subframe_expand_add_f32",
        "audio_apply_frame_mask_channel_major_f32",
    )
    for name in names:
        start = source.index(f"int {name}(")
        end = source.find("\nint ", start + 5)
        body = source[start : end if end >= 0 else len(source)]
        for call in ("malloc(", "calloc(", "realloc(", "free("):
            assert call not in body


def test_ctc_alignment_and_boundary_dp_are_dependency_light():
    scripts = ROOT / "version/v8/scripts"
    sys.path.insert(0, str(scripts))
    try:
        from cohere_asr_v2_alignment_v8 import (
            ctc_forced_align_spans,
            place_word_boundaries,
        )
    finally:
        sys.path.remove(str(scripts))
    logits = np.full((7, 4), -10.0, dtype=np.float32)
    logits[np.arange(7), [3, 1, 3, 2, 3, 2, 3]] = 10.0
    assert ctc_forced_align_spans(logits, [1, 2, 2], blank_id=3) == [
        (1, 2), (3, 4), (5, 6)
    ]
    starts = np.asarray([0.0, 4.0, 0.0, 0.0, 3.0, 0.0])
    ends = np.asarray([0.0, 0.0, 5.0, 0.0, 0.0, 4.0])
    assert place_word_boundaries(
        starts, ends, [(1, 2), (4, 5)], window=1, penalty=0.05,
        min_duration=1,
    ) == [(1, 2), (4, 5)]


def test_native_detokenizer_applies_cohere_decoder_contract(tmp_path: Path):
    runner = load_e2e_runner()
    tokenizer = {
        "model": {
            "type": "BPE",
            "vocab": {"<eos>": 0, "▁Well": 1, "<0x2C>": 2, "▁yes": 3},
        },
        "added_tokens": [{"id": 0, "content": "<eos>", "special": True}],
    }
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(tokenizer), encoding="utf-8")
    assert runner.decode_token_ids(path, [1, 2, 3, 0]) == "Well, yes"


def test_declarative_prompt_builder_validates_slots_and_vocab(tmp_path: Path):
    runner = load_e2e_runner()
    tokens = [
        "▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>",
        "<|verbatim|>", "<|clean|>", "<|en|>", "<|unklang|>",
    ]
    (tmp_path / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {token: index for index, token in enumerate(tokens)}}}),
        encoding="utf-8",
    )
    (tmp_path / "processor_config.json").write_text(
        json.dumps({
            "prompt_template": [
                "▁", "<|startofcontext|>", "<|startoftranscript|>",
                "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>",
            ],
            "prompt_slots": {
                "language": {"values": ["en"], "auto": "unklang"},
                "transcript_mode": {"values": ["verbatim", "clean"]},
            },
        }),
        encoding="utf-8",
    )
    from version.v8.scripts.audio_prompt_v8 import build_prompt_ids

    for language in ("en", None):
        for mode in ("clean", "verbatim"):
            assert build_prompt_ids(tmp_path, language, mode) == runner.build_prompt_ids(
                tmp_path, language, mode
            ).tolist()
    assert runner.build_prompt_ids(tmp_path, "en", "clean").tolist() == [
        0, 1, 2, 3, 5, 6
    ]
    assert runner.build_prompt_ids(tmp_path, None, "verbatim").tolist() == [
        0, 1, 2, 3, 4, 7
    ]
    assert runner.normalize_language_argument("auto") is None
    assert runner.normalize_language_argument("en") == "en"
    with pytest.raises(ValueError, match="unsupported.*language"):
        runner.build_prompt_ids(tmp_path, "fr", "verbatim")


def test_waveform_e2e_gate_has_explicit_numerical_bounds():
    source = (
        ROOT / "version/v8/scripts/run_cohere_asr_v2_nano_e2e_v8.py"
    ).read_text(encoding="utf-8")
    assert 'feature_comparison["max_abs"] <= 2.0e-4' in source
    assert 'feature_comparison["rmse"] <= 3.0e-6' in source
    assert "transcript_exact" in source


def _reference_mel_filters():
    mel_min = 0.0
    mel_max = 15.0 + np.log(8000.0 / 1000.0) * (27.0 / np.log(6.4))
    mel_freqs = np.linspace(mel_min, mel_max, 130)
    filter_freqs = 200.0 * mel_freqs / 3.0
    log_region = mel_freqs >= 15.0
    filter_freqs[log_region] = 1000.0 * np.exp(
        (np.log(6.4) / 27.0) * (mel_freqs[log_region] - 15.0)
    )
    fft_freqs = np.linspace(0, 8000, 257)
    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down = -slopes[:, :-2] / filter_diff[:-1]
    up = slopes[:, 2:] / filter_diff[1:]
    # The pinned processor preserves -0 at DC. NumPy maximum breaks
    # signed-zero ties differently on NEON and x86.
    triangle = np.minimum(down, up)
    reference = np.where(triangle < 0, 0.0, triangle).astype(np.float32)
    reference *= np.expand_dims(
        2.0 / (filter_freqs[2:130] - filter_freqs[:128]), 0
    )
    reference = np.ascontiguousarray(reference.T)
    return reference


def test_generated_rounded_slaney_filter_bank(tmp_path: Path):
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
    from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph

    graph = projection_graph(1, 128, 257)
    graph["name"] = "rounded_slaney_filter_bank"
    graph["native_entry"]["function"] = "ck_rounded_slaney_filter_bank"
    graph["activation_buffers"] = {"mel_filters": {"shape": [128, 257]}}
    graph["activation_bindings"] = {"mel_filters": "mel_filters"}
    graph["block_types"]["block"]["body"]["ops"] = [{
        "id": "slaney_filters",
        "op": "audio_mel_filters",
        "kernel": "audio_mel_filters_slaney_round_triangle_f32",
        "returns_status": True,
        "graph_slots": {"inputs": {}, "outputs": {"mel_filters": "mel_filters"}},
        "params": {"sample_rate": 16000, "n_fft": 512, "n_mels": 128},
    }]
    config = {"num_layers": 1, "embed_dim": 128, "intermediate_size": 128, "num_heads": 1,
              "num_kv_heads": 1, "head_dim": 128, "context_length": 1, "max_seq_len": 1}
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, {}, {}, source_config=config)
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("mel_filters", np.uint32), _reference_mel_filters().view(np.uint32))


def test_frontend_mel_filter_bank_is_generated_from_bundled_processor_policy(
    frontend_kernels, tmp_path: Path,
):
    runner = load_e2e_runner()
    library = frontend_kernels[-1]
    (tmp_path / "processor_config.json").write_text(json.dumps({
        "sampling_rate": 16000,
        "n_fft": 512,
        "feature_size": 128,
    }), encoding="utf-8")
    filters = runner.processor_mel_filters(library, tmp_path)
    assert filters.shape == (128, 257)
    assert filters.flags.c_contiguous
    assert np.isfinite(filters).all()

    np.testing.assert_array_equal(filters.view(np.uint32), _reference_mel_filters().view(np.uint32))

    long_source = (
        ROOT / "version/v8/scripts/run_cohere_asr_v2_long_audio_v8.py"
    ).read_text(encoding="utf-8")
    multilingual_source = (
        ROOT / "version/v8/scripts/certify_cohere_asr_v2_multilingual_v8.py"
    ).read_text(encoding="utf-8")
    assert 'frontend_fixture["mel_filters"]' not in long_source
    assert 'np.load(args.frontend_reference)["mel_filters"]' not in multilingual_source


def test_multilingual_certifier_rejects_empty_duplicate_and_nonfinite_evidence():
    certifier = load_multilingual_certifier()
    with pytest.raises(ValueError, match="nonempty samples"):
        certifier.select_language_samples({"samples": []})

    sample = {
        "sample_id": "fixture-en",
        "audio_sha256": "a" * 64,
        "language": "en",
        "outputs": {"verbatim": {}, "clean": {}},
    }
    with pytest.raises(ValueError, match="duplicate sample_id"):
        certifier.select_language_samples({"samples": [sample, dict(sample)]})
    selected = certifier.select_language_samples({"samples": [sample]})

    def case(mode: str, score: float = 1.0) -> dict:
        return {
            "sample_id": "fixture-en",
            "transcript_mode": mode,
            "language": "en",
            "audio": {"sha256": "a" * 64},
            "prompt_ids": [1, 2],
            "generated_token_ids": [1, 2, 3],
            "generated_score_top5": [{"ids": [3], "values": [score]}],
        }

    with pytest.raises(ValueError, match="nonempty cases"):
        certifier.validate_reference_cases({"cases": []}, selected)
    with pytest.raises(ValueError, match="duplicate case"):
        certifier.validate_reference_cases(
            {"cases": [case("verbatim"), case("verbatim")]}, selected
        )
    with pytest.raises(ValueError, match="non-finite"):
        certifier.validate_reference_cases(
            {"cases": [case("verbatim", float("nan")), case("clean")]},
            selected,
        )
    for changes, error in [
        (dict(audio={"sha256": "b" * 64}), "audio hash mismatch"),
        (dict(language="de"), "language mismatch"),
        (dict(generated_token_ids=[1, 4, 3]), "different prompt prefix"),
        (dict(generated_token_ids=[1, 2, 4, 3]), "score trajectory length"),
    ]:
        with pytest.raises(ValueError, match=error):
            certifier.validate_reference_cases(
                {"cases": [dict(case("verbatim"), **changes), case("clean")]}, selected
            )
    validated = certifier.validate_reference_cases(
        {"cases": [case("verbatim"), case("clean")]}, selected
    )
    assert set(validated) == {("fixture-en", "verbatim"), ("fixture-en", "clean")}


def test_concurrent_session_fingerprint_excludes_text_but_covers_timed_words():
    certifier = load_concurrent_certifier()
    result = {
        "tokens": [4, 17, 3],
        "text": "private transcript",
        "eos_reached": True,
        "alignment": {
            "alignment_error": None,
            "chunks": [{"text": "private", "timestamp": [0.1, 0.2]}],
        },
    }
    first = certifier.fingerprint(result)
    assert "private transcript" not in json.dumps(first)
    changed = json.loads(json.dumps(result))
    changed["alignment"]["chunks"][0]["timestamp"][1] = 0.21
    assert certifier.fingerprint(changed)["timed_words_sha256"] != first["timed_words_sha256"]


def test_long_audio_chunking_is_contiguous_bounded_and_quiet_seeking():
    scripts = ROOT / "version/v8/scripts"
    sys.path.insert(0, str(scripts))
    try:
        from run_cohere_asr_v2_long_audio_v8 import split_audio_energy
    finally:
        sys.path.remove(str(scripts))
    # Three candidate energy windows in the final context of the first chunk;
    # the middle one is quiet and must become the split boundary.
    waveform = np.ones(46, dtype=np.float32)
    waveform[32:36] = 0.0
    spans = split_audio_energy(
        waveform, sample_rate=1, max_seconds=40,
        boundary_context_seconds=12, energy_window_samples=4,
    )
    assert spans == [(0, 32), (32, 46)]
    assert spans[0][0] == 0
    assert spans[-1][1] == waveform.size
    assert all(left[1] == right[0] for left, right in zip(spans, spans[1:]))
    assert all(end - start <= 40 for start, end in spans)


def test_cached_decoder_and_long_audio_reports_have_fail_closed_gates():
    decoder = (
        ROOT / "version/v8/scripts/xray_cohere_asr_v2_decoder_v8.py"
    ).read_text(encoding="utf-8")
    long_runner = (
        ROOT / "version/v8/scripts/run_cohere_asr_v2_long_audio_v8.py"
    ).read_text(encoding="utf-8")
    assert "class CachedDecoderSession" in decoder
    assert "cache capacity exceeded" in decoder
    assert '"complete_source_coverage"' in long_runner
    assert '"monotonic_word_timestamps"' in long_runner
    assert '"numerical_mismatch"' in long_runner


def test_multilingual_alignment_localizes_one_tick_without_disclosing_text():
    compare = load_multilingual_certifier().compare_word_times
    actual = [{"text": "private", "timestamp": [0, 0.23]}]
    assert compare(actual, [["private", 0, 0.23]])["timestamps_exact"]
    drift = compare(actual, [["private", 0, 0.22]])
    assert not drift["timestamps_exact"]
    assert drift["max_timestamp_abs_seconds"] == pytest.approx(0.01)
    assert drift["first_timestamp_mismatch"] == dict(
        word_index=0, boundary="end", actual=0.23, reference=0.22
    )
    assert "private" not in json.dumps(drift)
    different = compare(actual, [["other", 0, 1.10]])
    assert not different["timestamps_exact"]
    assert different["max_timestamp_abs_seconds"] is None
    with pytest.raises(ValueError, match="non-finite timestamp"):
        compare(actual, [["private", 0, float("nan")]])


def test_multilingual_publisher_only_report_never_claims_token_parity(tmp_path, monkeypatch):
    from types import SimpleNamespace

    cert = load_multilingual_certifier()
    audio = tmp_path / "fixture.wav"
    audio.write_bytes(b"fixture")
    samples = tmp_path / "samples.json"
    output = tmp_path / "report.json"
    modes = ("clean", "verbatim")
    samples.write_text(json.dumps({"samples": [{
        "sample_id": "fixture", "language": "en", "audio": audio.name,
        "audio_sha256": cert.identity(audio)["sha256"],
        "outputs": {mode: {"transcript": "test", "words": [["test", 0, 1]]} for mode in modes},
    }]}))
    argv = [
        "certify", "--model", str(tmp_path), "--engine", "unused", "--audio-lib", "unused",
        "--samples", str(samples), "--audio-root", str(tmp_path), "--output", str(output),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(cert, "Kernels", lambda *_: SimpleNamespace(audio=None, provenance=dict))
    monkeypatch.setattr(cert, "BumpWeights", lambda _: SimpleNamespace(path=audio, manifest_path=samples))
    monkeypatch.setattr(cert, "build_prompt_ids", lambda *_: np.array([1, 2]))
    for name in ("AlignmentTokenizer", "processor_mel_filters", "load_pcm16_mono"):
        monkeypatch.setattr(cert, name, lambda *_: None)
    alignment = {"chunks": [{"text": "test", "timestamp": [0, 1]}], "alignment_error": None}
    monkeypatch.setattr(cert, "transcribe_chunk", lambda *args, **kwargs: dict(
        tokens=[3], text="test", alignment=alignment, eos_reached=True, forced_reference=None, timing={}
    ))
    assert cert.main() == 0
    report = json.loads(output.read_text())
    assert report["token_reference_available"] is False
    for case in report["cases"]:
        assert case["tokens_exact"] is None and case["prompt_exact"] is None
        assert case["transcript_exact"] and case["timestamps_exact"]

    reference = tmp_path / "reference.json"
    argv.extend(["--reference-report", str(reference)])
    reference.write_text(json.dumps({"cases": [{
        "sample_id": "fixture", "language": "en", "transcript_mode": mode,
        "audio": cert.identity(audio), "transcript": "test", "alignment": alignment,
        "prompt_ids": [1], "generated_token_ids": [1, 3],
        "generated_score_top5": [{"ids": [3], "values": [1.0]}],
    } for mode in modes]}))
    assert cert.main() == 1
    for case in json.loads(output.read_text())["cases"]:
        assert case["prompt_exact"] is False and case["tokens_exact"] is True
