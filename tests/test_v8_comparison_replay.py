"""Run existing independent numerical comparisons through generated C entries."""

import ctypes as ct
from pathlib import Path

import pytest

from tests.v8_provider_helpers import engine
from tests import test_v8_circuit_providers as reference
from tests import test_v8_gate_providers as gates
from scripts.check_kernel_source_abi import signature
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay
from codegen_checked_calls_v8 import _kernel_map

ROOT = Path(__file__).resolve().parents[1]


def checked_entry(tmp_path, provider, *, mode=None):
    spec = _kernel_map(ROOT, provider, replay=True)
    impl = spec["impl"]
    symbol = impl["function"]
    result, signature_args = signature(symbol, impl["c_declaration"])
    assert result in ("void", "int", "ck_attention_status_t")
    params, args, positions, dimensions = [], [], [], {}
    repeated = []
    for i, (arg, abi) in enumerate(zip(signature_args, spec["call_abi"]["params"], strict=True)):
        name, source = arg["name"], abi["source"]
        assert abi["name"] == name
        expr = "p_" + name
        if source.startswith("const:"):
            expr = source[6:]
        elif source in dimensions:
            expr = dimensions[source]
            repeated.append((i, next(j for j, a in enumerate(args) if a["expr"] == expr)))
        else:
            if source.startswith("dim:"):
                dimensions[source] = expr
            params.append({"name": expr, "c_type": arg["type"]})
            positions.append(i)
        args.append({"name": name, "source": source, "expr": expr})

    op = dict(
        template_op_id="comparison",
        function=symbol,
        call_abi=dict(kernel_id=provider, source_file=spec["_source_file"]),
        args=args,
        returns_status=result != "void",
    )
    phase = (
        spec.get("selection", {}).get("phases")
        or spec.get("provides", {}).get("execution.phase")
        or (
            ["backward"]
            if spec.get("modes", {}).get("backward")
            else ["prefill"] if spec["modes"].get("inference") else ["training"]
        )
    )
    *_, entry = compile_checked_provider_replay(
        tmp_path,
        dict(function="ck_compare", params=params),
        [op],
        mode=mode or phase[0],
        provider_warnings="report",
        target_isa="portable" if "sliding" in symbol else "avx2_fma_f16c",
    )

    def run(*values):
        assert len(values) == len(args)
        for index, first in repeated:
            actual = getattr(values[index], "value", values[index])
            expected = getattr(values[first], "value", values[first])
            assert actual == expected, (symbol, args[index]["source"])
        # Preserve the oracle's concrete pointer types for borrowed buffers.
        if hasattr(run, "argtypes"):
            entry.argtypes = [run.argtypes[i] for i in positions]
        rc = entry(*(values[i] for i in positions))
        run.calls += 1
        if result == "void":
            assert rc == 0
        return rc

    run.full_types = [
        (
            ct.c_void_p
            if "*" in a["type"]
            else {"size_t": ct.c_size_t, "uint64_t": ct.c_uint64, "float": ct.c_float}.get(
                a["type"], ct.c_int
            )
        )
        for a in signature_args
    ]
    run.calls = 0
    return symbol, run


class Replay:
    """Delegate auxiliary calls to the fixture, substituting only the provider under test."""

    def __init__(self, engine, symbol, run):
        self.engine = engine
        setattr(self, symbol, run)

    def __getattr__(self, name):
        return getattr(self.engine, name)


CASES = {
    "gelu_ggml_inplace": (gates.test_inplace_gelu, []),
    "hyper_stream_inject_f32": (gates.test_hyper_injection, []),
    "recurrent_norm_gate_llama_avx2_forward": (gates.test_norm_gate, ["silu", "forward"]),
    "recurrent_silu_forward_ggml": (gates.test_recurrent_silu, []),
    "attn_gate_sigmoid_mul_pytorch_bf16_storage": (gates.test_attention_sigmoid_storage, []),
    "recurrent_norm_sigmoid_gate_llama_avx2_forward": (gates.test_norm_gate, ["sigmoid", "forward"]),
    "attention_forward_causal_head_major_gqa_flash_compact_token_output": (
        reference.test_gqa_layout,
        ["token"],
    ),
    "attention_forward_causal_head_major_gqa_flash_strided_f16kv": (
        reference.test_f16kv_prefill_workspace,
        [],
    ),
    "attention_forward_causal_head_major_gqa_flash_strided_gemma4_token_output": (
        reference.test_gemma4_strict_causal_token_output,
        [False],
    ),
    "attention_forward_causal_head_major_gqa_prefill_append_bf16cache_pytorch_contract": (
        reference.test_gqa_layout,
        ["append"],
    ),
    "attention_forward_causal_head_major_gqa_prefill_append_f16cache_flash_auto_qtile64": (
        reference.test_fp16_cache_append,
        ["auto"],
    ),
    "attention_forward_causal_head_major_gqa_prefill_append_f16cache_gemma4": (
        reference.test_gemma_cache,
        ["prefill", 0],
    ),
    "attention_forward_causal_head_major_gqa_prefill_append_f16cache_single_range": (
        reference.test_fp16_cache_append,
        ["single"],
    ),
    "attention_forward_causal_head_major_gqa_prefill_append_f16cache_sliding_gemma4": (
        reference.test_gemma_cache,
        ["prefill", 2],
    ),
    "attention_forward_decode_head_major_gqa_bf16cache_pytorch_contract": (
        reference.test_bf16_cache_decode,
        [],
    ),
    "attention_forward_decode_head_major_gqa_f16cache_gemma4_contract": (
        reference.test_gemma_cache,
        ["decode", 0],
    ),
    "attention_forward_decode_head_major_gqa_f16cache_sliding_gemma4_contract": (
        reference.test_gemma_cache,
        ["decode", 2],
    ),
    "attention_forward_decode_head_major_gqa_flash": (reference.test_gqa_layout, ["flash"]),
    "attention_forward_decode_head_major_gqa_flash_f16cache": (reference.test_decode, ["f16cache"]),
    "attention_forward_decode_head_major_gqa_flash_f16cache_contract": (
        reference.test_decode,
        ["f16cache_contract"],
    ),
    "attention_forward_decode_head_major_gqa_flash_f16kv": (reference.test_decode, ["f16kv"]),
    "attention_forward_decode_head_major_gqa_regular": (reference.test_gqa_layout, ["regular"]),
    "attention_forward_full_head_major_gqa_flash_strided": (reference.test_siglip_full_attention, [True]),
    "attention_forward_full_head_major_gqa_flash_strided_gemma4": (
        reference.test_gemma4_full_unit_scale,
        [True],
    ),
    "attention_forward_full_head_major_gqa_sdpa_bf16_storage": (
        reference.test_full_grouped_attention,
        ["bf16"],
    ),
    "attention_forward_full_head_major_gqa_tiled_f16kv_fp32_strided": (
        reference.test_full_grouped_attention,
        ["f16kv"],
    ),
    "deepseek_mla_attention_decode_f32": (reference.test_mla, ["decode"]),
    "deepseek_mla_attention_f32": (reference.test_mla, ["prefill"]),
    "final_logit_scale_f32": (reference.test_logits, ["final_logit_scale_f32"]),
    "final_logit_scale_muse_pytorch_bf16_storage": (
        reference.test_logits,
        ["final_logit_scale_muse_pytorch_bf16_storage"],
    ),
    "final_logit_softcap_muse_pytorch_bf16_storage": (
        reference.test_logits,
        ["final_logit_softcap_muse_pytorch_bf16_storage"],
    ),
    "gemm_nt_f16_clipped_n8": (reference.test_gemma4_clipped_projection, []),
    "gemv_q5_k": (reference.test_q5_vector, []),
    "kv_cache_store_batch_f16": (reference.test_cache_storage, ["kv_cache_store_batch_f16"]),
    "kv_cache_store_batch_f32": (reference.test_cache_storage, ["kv_cache_store_batch_f32"]),
    "kv_cache_store_f16": (reference.test_cache_storage, ["kv_cache_store_f16"]),
    "logits_copy_to_position": (reference.test_logits_position, []),
    "moe_softmax_topk_router_llama_f32": (reference.test_full_softmax_router, ["llama_f32"]),
    "moe_softmax_topk_router_pytorch_bf16": (reference.test_full_softmax_router, ["pytorch_bf16"]),
    "mrope_qk_text": (reference.test_mrope, ["text"]),
    "mrope_qk_text_imrope": (reference.test_mrope, ["text_imrope"]),
    "ple_gate_conv_inject_llama_bf16": (reference.test_ple_stages, ["bf16"]),
    "ple_gate_conv_inject_llama_fp16": (reference.test_ple_stages, ["fp16"]),
    "qk_norm_forward_fp64_sum": (reference.test_qk_double_sum, []),
    "qk_norm_muse_unweighted_scaled_pytorch_bf16_storage": (reference.test_muse_qk, []),
    "recurrent_norm_gate_pytorch_bf16_storage": (reference.test_recurrent_gate, ["silu"]),
    "recurrent_norm_sigmoid_gate_pytorch_bf16_storage": (reference.test_recurrent_gate, ["sigmoid"]),
    "recurrent_qk_l2_norm_pytorch_bf16_storage": (reference.test_grouped_l2, []),
    "recurrent_silu_forward_pytorch_bf16_storage": (reference.test_recurrent_silu, []),
    "rmsnorm_forward_fp64_sum": (reference.test_rms, ["fp64_sum"]),
    "rmsnorm_forward_qwen3next_pytorch_bf16_storage": (reference.test_qwen_rms, []),
    "rmsnorm_forward_strided_f32": (reference.test_rms, ["strided_f32"]),
    "rmsnorm_unweighted_llama_f32": (reference.test_unweighted_rmsnorm_fp32, []),
    "rmsnorm_muse_centered_pytorch_bf16_storage": (reference.test_muse_norm, ["centered"]),
    "rmsnorm_muse_unweighted_pytorch_bf16_storage": (reference.test_muse_norm, ["unweighted"]),
    "rmsnorm_muse_weighted_pytorch_bf16_storage": (reference.test_muse_norm, ["weighted"]),
    "rope_forward_qk_gemma4v_vision_xy": (reference.test_split_rope, ["vision"]),
    "rope_forward_qk_split_direct_muse_pytorch_bf16_storage": (reference.test_split_rope, ["muse"]),
    "ssm_conv1d_forward_pytorch_bf16_storage": (reference.test_ssm_storage, []),
    "swiglu_forward_ggml": (reference.test_ggml_swiglu, [False]),
}


@pytest.mark.parametrize("provider", CASES)
def test_generated_comparison(tmp_path, provider, engine, monkeypatch):
    phases = ("prefill", "decode") if provider in {
        "moe_softmax_topk_router_llama_f32", "ple_gate_conv_inject_llama_bf16",
        "ple_gate_conv_inject_llama_fp16", "swiglu_forward_ggml",
    } else (None,)
    for phase in phases:
        work = tmp_path / (phase or "default")
        work.mkdir()
        _compare_phase(work, provider, engine, monkeypatch, phase)


def _compare_phase(tmp_path, provider, engine, monkeypatch, phase):
    symbol, run = checked_entry(tmp_path, provider, mode=phase)
    oracle, args = CASES[provider]
    if oracle is reference.test_gemma4_strict_causal_token_output:
        args = [monkeypatch, *args]
    options = {}
    if (oracle is reference.test_gqa_layout and args == ["token"]) or oracle in (
        reference.test_rms,
        reference.test_f16kv_prefill_workspace,
    ):
        options["compact"] = True
    oracle(Replay(engine, symbol, run), *args, **options)
    assert run.calls, f"oracle did not call {symbol}"


AUDIO_CASES = {
    "attention_forward_query_key_head_major_f32": (
        "attention_lib",
        "_check_cross_attention",
        ["audio_cross_attention_unequal_small", 3, 5, 17, 8],
    ),
    "attention_forward_query_key_head_major_f32_decode_heads": (
        "attention_lib",
        "_check_cross_attention",
        ["audio_cross_attention_whisper_decode", 6, 1, 1500, 64],
    ),
    "attention_forward_query_key_head_major_f32_packed_k": (
        "attention_lib",
        "_check_cross_attention",
        ["audio_cross_attention_unequal_small", 3, 5, 17, 8],
    ),
    "attention_forward_query_key_head_major_tiled_f16kv_fp32": (
        "attention_lib",
        "check_tiled_f16kv_encoder_attention",
        [],
    ),
    "audio_argmax_first_f32": ("lib", "test_argmax_first_matches_numpy_across_vector_lane_ties", []),
    "audio_batch_norm_inference_channel_major_f32": ("lib", "check_batch_norm_inference", []),
    "audio_conformer_relative_attention_f32": ("lib", "check_conformer_relative_attention", []),
    "audio_conv1d_channel_major_f32": ("lib", "_check_conv", ["audio_conv1d_whisper_stem1", 80, 384, 16, 1]),
    "audio_conv1d_channel_major_grouped_f32": ("lib", "check_grouped_conv1d", []),
    "audio_conv2d_whc_grouped_f32": ("lib", "check_grouped_conv2d", []),
    "audio_fastconformer_block_f32": ("lib", "check_fastconformer_block", []),
    "audio_fastconformer_subsampling_f32": ("lib", "check_fastconformer_subsampling", []),
    "audio_feature_normalize_per_feature_f32": ("lib", "check_per_feature_normalization", []),
    "audio_glu_split_channel_major_f32": ("lib", "check_split_glu", []),
    "audio_hann_window_f32": ("lib", "check_hann_window", []),
    "audio_log_mel_time_major_f32": ("lib", "check_centered_window_stft_and_log_mel", []),
    "audio_log_mel_time_major_model_filter_f32": ("lib", "check_centered_window_stft_and_log_mel", []),
    "audio_lstm_step_f32": ("lib", "check_lstm_step", []),
    "audio_pad_or_truncate_f32": ("lib", "check_pad_or_truncate", []),
    "audio_pcm_s16_to_mono_f32": ("lib", "check_pcm", []),
    "audio_preemphasis_f32": ("lib", "check_preemphasis", []),
    "audio_relative_shift_f32": ("lib", "check_relative_shift", []),
    "audio_relative_sinusoidal_position_f32": ("lib", "check_relative_sinusoidal_position", []),
    "audio_resample_linear_f32": ("lib", "check_resample", []),
    "audio_resample_windowed_sinc_f32": ("lib", "check_bandlimited_resample", []),
    "audio_scaled_residual_add_f32": (
        "lib",
        "test_scaled_residual_add_preserves_separate_fp32_operations",
        [],
    ),
    "audio_scaled_residual_add_runtime_f32": (
        "lib",
        "test_scaled_residual_add_preserves_separate_fp32_operations",
        [],
    ),
    "audio_stft_power_centered_model_window_f32": ("lib", "check_centered_window_stft_and_log_mel", []),
    "audio_stft_power_centered_window_f32": ("lib", "check_centered_window_stft_and_log_mel", []),
    "audio_stft_power_fft400_f32": ("lib", "check_precomputed_stft", []),
    "audio_stft_power_precomputed_f32": ("lib", "check_precomputed_stft", []),
    "audio_stft_precompute_tables_f32": ("lib", "check_precomputed_stft", []),
    "audio_transpose_channel_to_token_f32": ("lib", "check_transpose", []),
    "audio_wav_decode_memory_pcm16_mono_window_f32": ("lib", "check_wav_pcm16", []),
    "audio_whisper_log_mel_from_power_f32": ("lib", "check_global_log_mel_window", []),
    "audio_whisper_log_mel_window_wav_pcm16_f32": ("lib", "check_global_log_mel_window", []),
    "audio_whisper_mel_filters_slaney_f32": ("lib", "check_global_log_mel_window", []),
    "gelu_erf_fp64_f32_inplace": ("gelu_lib", "check_pytorch_erf_gelu", []),
    "gelu_erf_fp64_f32_parallel_dispatch": ("gelu_lib", "check_pytorch_erf_gelu", []),
}


@pytest.fixture(scope="module")
def audio_reference():
    import importlib.util

    path = ROOT / "unittest" / "test_audio_encoder.py"
    spec = importlib.util.spec_from_file_location("audio_reference", path)
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(path.parent))
        spec.loader.exec_module(module)
        yield module


@pytest.mark.parametrize("provider", AUDIO_CASES)
def test_audio_comparison(tmp_path, provider, audio_reference, monkeypatch):
    symbol, run = checked_entry(tmp_path, provider)
    library, method, args = AUDIO_CASES[provider]
    runtime = getattr(audio_reference, library)
    run.argtypes = getattr(runtime, symbol).argtypes
    monkeypatch.setattr(audio_reference, library, Replay(runtime, symbol, run))
    getattr(audio_reference, method)(*args)
    assert run.calls, f"oracle did not call {symbol}"


NATIVE_REFERENCES = {
    "deepseek_mla_kv_decompress_bf16": (
        "unittest/test_deepseek_reference_kernels.py",
        "test_mla_kv_decompress_bf16_preserves_pytorch_storage_boundary",
        [],
    ),
    "deepseek_mla_partial_rope_concat_packed_bf16_storage": (
        "unittest/test_deepseek_reference_kernels.py",
        "test_mla_partial_rope_concat_packed_preserves_pytorch_bf16_stages",
        [],
    ),
    "hyper_connection_mix_bf16": ("unittest/test_hyper_connection_bf16.py", "test_expand_mix_and_inject", []),
    "hyper_stream_expand_bf16": ("unittest/test_hyper_connection_bf16.py", "test_expand_mix_and_inject", []),
    "hyper_stream_expand_f32": (
        "unittest/test_hyper_connection_quantized.py",
        "test_f32_stream_expand_preserves_quantized_embedding_values",
        [],
    ),
    "hyper_stream_inject_bf16": ("unittest/test_hyper_connection_bf16.py", "test_expand_mix_and_inject", []),
    "mrope_qk_text_imrope_bf16_pytorch_storage": (
        "unittest/bf16/test_text_mrope_pytorch_bf16.py",
        "run_case",
        [2, 3, 700],
    ),
    "mrope_qk_text_imrope_positions_bf16_pytorch_storage": (
        "unittest/bf16/test_text_mrope_positions_pytorch_bf16.py",
        "run_case",
        [3, 700],
    ),
    "multimodal_mrope_positions_2d": (
        "unittest/test_multimodal_bridge_kernels.py",
        "test_mrope_positions_match_text_grid_text_contract",
        [],
    ),
    "multimodal_prefix_insert_f32": (
        "unittest/test_multimodal_bridge_kernels.py",
        "test_prefix_insert_preserves_rows_and_destination_tail",
        [],
    ),
    "ple_gate_conv_inject_bf16": (
        "unittest/test_qwen4_exp_ple_bf16.py",
        "test_gate_and_dilated_conv_match_pytorch_bf16",
        [],
    ),
    "ple_gate_conv_inject_fp16": (
        "unittest/test_qwen4_exp_ple_quantized.py",
        "test_fp16_conv_provider_does_not_interpret_weights_as_bf16",
        [],
    ),
    "ple_ngram_embed_bf16": (
        "unittest/test_qwen4_exp_ple_bf16.py",
        "test_ngram_embedding_is_chunk_stable_and_respects_eos",
        [],
    ),
    "ple_ngram_embed_q5_0": (
        "unittest/test_qwen4_exp_ple_quantized.py",
        "test_q5_0_embedding_reads_selected_rows_with_quantized_stride",
        [],
    ),
    "position_embeddings_add_tiled_2d_align_corners_bf16": (
        "unittest/bf16/test_vision_position_storage_bf16.py",
        "test_align_corners_storage",
        [],
    ),
    "position_embeddings_add_tiled_2d_align_corners_fp32_interp_bf16": (
        "unittest/bf16/test_vision_position_fp32_interp_bf16.py",
        "_run_case",
        [4, 6, 5, 32, 700],
    ),
    "qsa_index_select_bf16": (
        "unittest/test_qwen4_exp_qsa_bf16.py",
        "test_index_selection_matches_block_oracle_and_is_chunk_stable",
        [],
    ),
    "recurrent_conv_state_update_backward_f32": (
        "unittest/test_recurrent_conv_state_update.py",
        "test_small_case",
        [],
    ),
    "yarn_rope_cache_explicit_positions_bf16": (
        "unittest/test_instella_yarn_rope.py",
        "test_instella_yarn_cache_fp32_and_bf16",
        [],
    ),
    "yarn_rope_cache_explicit_positions_f32": (
        "unittest/test_instella_yarn_rope.py",
        "test_instella_yarn_cache_fp32_and_bf16",
        [],
    ),
}


@pytest.mark.parametrize("provider", NATIVE_REFERENCES)
def test_native_reference(tmp_path, provider, engine, monkeypatch):
    import importlib.util
    import unittest

    file, method, args = NATIVE_REFERENCES[provider]
    spec = importlib.util.spec_from_file_location("comparison_reference", ROOT / file)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.syspath_prepend(str(ROOT / "unittest"))
    spec.loader.exec_module(module)
    symbol, run = checked_entry(tmp_path, provider)
    lib = getattr(module, "LIB", None) or module.lib
    original = getattr(lib, symbol)
    run.argtypes = original.argtypes or run.full_types
    # Some fixtures cache their function handles at import time.
    for name, value in list(vars(module).items()):
        if value is original:
            monkeypatch.setattr(module, name, run)
    monkeypatch.setattr(lib, symbol, run)
    if hasattr(module, method):
        getattr(module, method)(*args)
    else:
        (cls,) = [
            x
            for x in vars(module).values()
            if isinstance(x, type) and issubclass(x, unittest.TestCase) and hasattr(x, method)
        ]
        cls(method).debug()
    assert run.calls, f"{method} did not execute {symbol}"
