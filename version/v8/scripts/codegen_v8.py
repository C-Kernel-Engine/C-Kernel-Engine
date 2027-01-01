#!/usr/bin/env python3
from __future__ import annotations

"""
v8 codegen wrapper.

v8 keeps its own vendored emitter copy so multimodal bring-up can evolve
without reaching back into version/v7. For encoder-only vision graphs we inject
minimal safe defaults and then delegate to the local v8 emitter copy.
"""

import argparse
import copy
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import codegen_core_v8  # type: ignore  # noqa: E402
import codegen_checked_calls_v8  # type: ignore  # noqa: E402
import codegen_prefill_v8  # type: ignore  # noqa: E402
from vision_bridge_runtime_v8 import resolve_vision_bridge_contract  # type: ignore  # noqa: E402


_WHISPER_AUDIO_FRONTEND_OPS = {
    "audio_wav_decode",
    "audio_resample",
    "audio_pad_or_truncate",
    "audio_stft_tables",
    "audio_stft",
    "audio_mel_filters",
    "audio_log_mel",
    "audio_feature_window",
}

_NORMALIZED_LOG_MEL_FRONTEND_OPS = {
    "audio_wav_decode",
    "audio_preemphasis",
    "audio_hann_window",
    "audio_stft_tables",
    "audio_stft",
    "audio_mel_filters",
    "audio_log_mel",
    "audio_feature_normalize",
}

_MODEL_ASSET_LOG_MEL_FRONTEND_OPS = {
    "audio_wav_decode",
    "audio_preemphasis",
    "audio_stft_tables",
    "audio_stft",
    "audio_log_mel",
    "audio_feature_normalize",
}

_OPTIONAL_DITHER_FRONTEND_OPS = {
    "audio_torch_cpu_randn",
    "audio_dither",
}

_AUDIO_FRONTEND_OPS = (
    _WHISPER_AUDIO_FRONTEND_OPS
    | _NORMALIZED_LOG_MEL_FRONTEND_OPS
    | _MODEL_ASSET_LOG_MEL_FRONTEND_OPS
    | _OPTIONAL_DITHER_FRONTEND_OPS
)
_AUDIO_SUBSAMPLING_OPS = {"audio_fastconformer_subsampling"}
_AUDIO_FASTCONFORMER_BLOCK_OPS = {
    "audio_relative_position",
    "audio_fastconformer_block",
}
_AUDIO_ENCODER_PROJECTION_OPS = {"audio_encoder_projection"}
_AUDIO_ENCODER_FINALIZE_OPS = {"audio_encoder_finalize"}
_AUDIO_DECODER_BLOCK_OPS = {"audio_transformer_decoder_block"}
_AUDIO_DECODER_FINALIZE_OPS = {"audio_transformer_decoder_finalize"}
_AUDIO_TDT_OPS = {
    "audio_tdt_embedding",
    "audio_tdt_lstm",
    "audio_tdt_projection",
    "audio_tdt_joint_add",
    "audio_tdt_relu",
    "audio_tdt_joint_head",
    "audio_tdt_argmax",
}


def _has_audio_frontend(op_names: set[str]) -> bool:
    return (
        _WHISPER_AUDIO_FRONTEND_OPS.issubset(op_names)
        or _NORMALIZED_LOG_MEL_FRONTEND_OPS.issubset(op_names)
        or _MODEL_ASSET_LOG_MEL_FRONTEND_OPS.issubset(op_names)
    )


def _init_has_tokenizer_api(init_call_obj: Dict[str, Any] | None) -> bool:
    if not isinstance(init_call_obj, dict):
        return False
    for op in init_call_obj.get("operations", []):
        if not isinstance(op, dict):
            continue
        c_code = op.get("c_code")
        if isinstance(c_code, dict) and "ck_model_has_tokenizer" in str(
            c_code.get("api_functions") or ""
        ):
            return True
    return False


def _init_has_chat_contract(init_call_obj: Dict[str, Any] | None) -> bool:
    if not isinstance(init_call_obj, dict):
        return False
    contract = init_call_obj.get("chat_contract")
    if not isinstance(contract, dict):
        contract = (init_call_obj.get("config") or {}).get("chat_contract")
    if not isinstance(contract, dict):
        for op in init_call_obj.get("operations", []):
            if not isinstance(op, dict):
                continue
            c_code = op.get("c_code")
            if isinstance(c_code, dict) and "ck_model_format_chat" in str(
                c_code.get("api_functions") or ""
            ):
                return True
    return bool(
        isinstance(contract, dict)
        and contract.get("turn_prefix")
        and contract.get("assistant_generation_prefix")
    )


def _emit_runtime_capability_api(
    ir_obj: Dict[str, Any],
    layout_obj: Dict[str, Any],
    init_call_obj: Dict[str, Any] | None,
    generation_config: Dict[str, Any] | None = None,
    *,
    has_mixed_prefill: bool = False,
    row_layout_obj: Dict[str, Any] | None = None,
) -> str:
    """Emit a versioned descriptor from declared IR/configuration semantics."""
    config = dict(ir_obj.get("config", {}) or {})
    layout_config = dict(layout_obj.get("config", {}) or {})
    for key, value in layout_config.items():
        config.setdefault(key, value)
    operations = [op for op in ir_obj.get("operations", []) if isinstance(op, dict)]
    op_names = {str(op.get("op", "")) for op in operations}
    buffers = (
        (layout_obj.get("memory", {}) or {})
        .get("activations", {})
        .get("buffers", [])
        or []
    )
    buffer_names = {str(row.get("name", "")) for row in buffers if isinstance(row, dict)}
    by_name = {
        str(row.get("name", "")): row for row in buffers if isinstance(row, dict)
    }
    bridge = resolve_vision_bridge_contract(layout_obj, by_name)

    scope = str(config.get("artifact_scope") or "").strip().lower()
    has_encoder_input = _has_audio_frontend(op_names) or "image_input" in buffer_names
    has_decoder_state = bool(
        {"logits", "kv_cache"}.intersection(buffer_names)
        or {"logits", "kv_cache_store"}.intersection(op_names)
    )
    encoder_only = scope == "encoder_only" or (
        not scope and has_encoder_input and not has_decoder_state
    )
    decoder_only = scope == "decoder_only" or (
        not scope and has_decoder_state and not has_encoder_input
    )
    if encoder_only:
        role = "CK_MODEL_ROLE_ENCODER"
    elif decoder_only:
        role = "CK_MODEL_ROLE_DECODER"
    else:
        role = "CK_MODEL_ROLE_COMBINED"

    capabilities = ["CK_MODEL_CAP_INIT"]
    from sequence_state_contract_v8 import resolve_sequence_state_contract

    sequence_config = dict(config)
    sequence_config.update(layout_config)  # Match codegen_core_v8.generate.
    if not encoder_only and resolve_sequence_state_contract(layout_obj, sequence_config, operations):
        capabilities.append("CK_MODEL_CAP_SEQUENCE_STATE_SWITCH")
        capabilities.append("CK_MODEL_CAP_SEQUENCE_CHECKPOINT")
        from batch_decode_contract_v8 import resolve_two_row_batch_contract
        if (
            codegen_core_v8._infer_logits_layout(sequence_config, layout_obj) == "last"
            and resolve_two_row_batch_contract(
                operations, layout_obj, sequence_config,
                row_layout=row_layout_obj)
        ):
            capabilities.append("CK_MODEL_CAP_BATCH_DECODE_TWO_ROWS")
    if buffers:
        capabilities.append("CK_MODEL_CAP_NAMED_ACTIVATIONS")
    if not encoder_only:
        capabilities.extend(
            ["CK_MODEL_CAP_AUTOREGRESSIVE_DECODE", "CK_MODEL_CAP_XRAY_KV"]
        )
    if _init_has_tokenizer_api(init_call_obj):
        capabilities.extend(
            ["CK_MODEL_CAP_TEXT_ENCODE", "CK_MODEL_CAP_TOKEN_DECODE"]
        )
    if _init_has_chat_contract(init_call_obj):
        capabilities.append("CK_MODEL_CAP_CHAT_FORMAT")
    special_tokens = (
        init_call_obj.get("special_tokens", {})
        if isinstance(init_call_obj, dict)
        else {}
    )
    if isinstance(special_tokens, dict):
        try:
            eos_token_id = int(special_tokens.get("eos_token_id", -1))
        except (TypeError, ValueError):
            eos_token_id = -1
        if eos_token_id >= 0:
            capabilities.append("CK_MODEL_CAP_STOP_TOKENS")
    if has_mixed_prefill and not encoder_only:
        capabilities.append("CK_MODEL_CAP_MIXED_EMBEDDING_PREFILL")
    if bool(config.get("uses_cross_attention")):
        capabilities.append("CK_MODEL_CAP_ENCODER_MEMORY")
    encoder_output_name = str(
        bridge.get("named_activation") or bridge.get("fallback_buffer_name") or ""
    )
    encoder_output_tokens = int(bridge.get("prefix_tokens", 0) or 0)
    encoder_output_dim = int(bridge.get("embed_dim", 0) or 0)
    # The native descriptor returns const float **. Narrow activations are
    # available by name to typed consumers, never through this FP32 ABI.
    if bridge["storage_dtype"] != "fp32":
        encoder_output_name = ""
        encoder_output_tokens = encoder_output_dim = 0
    if encoder_only and encoder_output_name and encoder_output_tokens > 0 and encoder_output_dim > 0:
        capabilities.append("CK_MODEL_CAP_ENCODER_OUTPUT")
    if _has_audio_frontend(op_names):
        capabilities.append("CK_MODEL_CAP_AUDIO_WAV_ENCODER")
    image_tensor_api = ""
    image_buf = by_name.get("image_input")
    image_height = int(config.get("image_height", config.get("image_size", 0)) or 0)
    image_width = int(config.get("image_width", config.get("image_size", 0)) or 0)
    image_nbytes = int(
        (image_buf or {}).get("size_bytes", (image_buf or {}).get("size", 0)) or 0
    )
    image_pixels = image_height * image_width
    image_channels = (
        image_nbytes // (image_pixels * 4)
        if image_pixels > 0 and image_nbytes > 0 and image_nbytes % (image_pixels * 4) == 0
        else 0
    )
    if encoder_only and image_buf and image_channels > 0:
        # This is deliberately not RAW_IMAGE_ENCODER: the generated runtime
        # currently accepts the circuit's normalized FP32 image tensor.
        capabilities.append("CK_MODEL_CAP_IMAGE_TENSOR_ENCODER")
        image_tensor_api = f"""
CK_EXPORT int ck_model_get_image_tensor_shape(
    int *channels,
    int *height,
    int *width) {{
    if (!channels || !height || !width) return -1;
    *channels = {image_channels};
    *height = {image_height};
    *width = {image_width};
    return 0;
}}

CK_EXPORT int ck_model_run_image_tensor_f32(
    const float *data,
    int channels,
    int height,
    int width) {{
    if (!data) return -1;
    if (channels != {image_channels} || height != {image_height} || width != {image_width}) return -2;
    const uintptr_t pointer = ck_model_get_named_activation_ptr("image_input");
    if (!pointer) return -3;
    memcpy((void *)pointer, data, (size_t){image_nbytes});
    return ck_model_decode(0, NULL);
}}
"""
    if not encoder_only and isinstance(generation_config, dict) and generation_config.get(
        "decoder_start_token_id"
    ) is not None:
        capabilities.append("CK_MODEL_CAP_GENERATION_POLICY")

    context_length = int(config.get("context_length", config.get("max_seq_len", 0)) or 0)
    vocab_size = int(config.get("vocab_size", config.get("n_vocab", 0)) or 0)
    encoder_tokens = int(config.get("encoder_memory_length", 0) or 0)
    encoder_dim = int(config.get("embed_dim", 0) or 0) if encoder_tokens > 0 else 0
    primary_tokens = encoder_output_tokens if encoder_only else 0
    primary_dim = encoder_output_dim if encoder_only else 0
    caps_expr = " |\n        ".join(dict.fromkeys(capabilities))
    encoder_output_api = ""
    if encoder_only and encoder_output_name and primary_tokens > 0 and primary_dim > 0:
        encoder_output_api = f"""
CK_EXPORT int ck_model_get_encoder_output(
    const float **data,
    int *tokens,
    int *dim) {{
    if (!data || !tokens || !dim) return -1;
    const uintptr_t pointer = ck_model_get_named_activation_ptr({json.dumps(encoder_output_name)});
    if (!pointer) return -2;
    *data = (const float *)pointer;
    *tokens = {primary_tokens};
    *dim = {primary_dim};
    return 0;
}}
"""

    return f"""
/* Generated capability declaration. Hosts route by this descriptor and never
 * infer modality or execution policy from model names. */
static const CKModelRuntimeDescriptorV8 g_ck_runtime_descriptor_v8 = {{
    sizeof(CKModelRuntimeDescriptorV8),
    CK_MODEL_ABI_V8_VERSION,
    {caps_expr},
    {role},
    0,
    {context_length},
    {vocab_size},
    {encoder_tokens},
    {encoder_dim},
    {primary_tokens},
    {primary_dim},
    {{ 0, 0, 0, 0, 0, 0, 0, 0 }}
}};

CK_EXPORT uint32_t ck_model_get_abi_version(void) {{
    return CK_MODEL_ABI_V8_VERSION;
}}

CK_EXPORT uint64_t ck_model_get_capabilities(void) {{
    return g_ck_runtime_descriptor_v8.capabilities;
}}

CK_EXPORT int ck_model_get_runtime_descriptor(
    CKModelRuntimeDescriptorV8 *descriptor,
    size_t descriptor_size) {{
    if (!descriptor || descriptor_size < sizeof(CKModelRuntimeDescriptorV8)) return -1;
    memcpy(descriptor, &g_ck_runtime_descriptor_v8, sizeof(g_ck_runtime_descriptor_v8));
    return 0;
}}
{encoder_output_api}
{image_tensor_api}
"""



def _emit_generation_policy_api(config: Dict[str, Any] | None, *, file_worker=False) -> str:
    if not isinstance(config, dict) or config.get("decoder_start_token_id") is None:
        return ""
    start = int(config["decoder_start_token_id"])
    no_timestamps_raw = config.get("no_timestamps_token_id", -1)
    eos_raw = config.get("eos_token_id", -1)
    no_timestamps = int(no_timestamps_raw) if no_timestamps_raw is not None else -1
    eos = int(eos_raw) if eos_raw is not None else -1
    language_rows = []
    for marker, token_id in sorted((config.get("lang_to_id") or {}).items()):
        language = str(marker)
        if language.startswith("<|") and language.endswith("|>"):
            language = language[2:-2]
        language_rows.append((language, int(token_id)))
    task_rows = [
        (str(name), int(token_id))
        for name, token_id in sorted((config.get("task_to_id") or {}).items())
    ]
    suppress = [int(value) for value in (config.get("suppress_tokens") or [])]
    begin_suppress = [
        int(value) for value in (config.get("begin_suppress_tokens") or [])
    ]

    def lookup_lines(rows: list[tuple[str, int]], variable: str) -> str:
        return "\n".join(
            f"    if (strcmp({variable}, {json.dumps(name)}) == 0) return {token_id};"
            for name, token_id in rows
        )

    def int_array(name: str, values: list[int]) -> str:
        payload = ", ".join(str(value) for value in values) if values else "-1"
        return f"static const int32_t {name}[] = {{ {payload} }};"

    # A compiled file worker can extend older decoder artifacts without
    # changing the model library or the ordinary generation ABI.
    prefix = "static int ck_file" if file_worker else "CK_EXPORT int ck_model"
    length = "flags & CK_GENERATION_FLAG_TIMESTAMPS ? 3 : 4" if file_worker else "4"
    reject = "" if file_worker else "if (flags & CK_GENERATION_FLAG_TIMESTAMPS) return -3;"
    initial = config.get("max_initial_timestamp_index")
    timestamp_mask = (f"if (flags & CK_GENERATION_FLAG_TIMESTAMPS) return ck_timestamp_mask("
                      f"logits, vocab_size, generated_tokens, generated_count, {no_timestamps}, "
                      f"{eos}, {int(initial) if initial is not None else -1});") if file_worker else ""
    eos_api = "" if file_worker else f"CK_EXPORT int32_t ck_model_get_generation_eos_token(void) {{ return {eos}; }}"
    return f"""
/* Decoder generation policy generated from generation_config.json. */
{int_array("g_ck_suppress_tokens", suppress)}
{int_array("g_ck_begin_suppress_tokens", begin_suppress)}

static int32_t ck_generation_language_token(const char *language) {{
    if (!language) return -1;
{lookup_lines(language_rows, "language")}
    return -1;
}}

static int32_t ck_generation_task_token(const char *task) {{
    if (!task) return -1;
{lookup_lines(task_rows, "task")}
    return -1;
}}

{prefix}_build_generation_prefix(
    const char *language,
    const char *task,
    uint32_t flags,
    int32_t *tokens,
    int capacity) {{
    const int32_t language_token = ck_generation_language_token(language);
    const int32_t task_token = ck_generation_task_token(task);
    {reject}
    const int required = {length};
    if (language_token < 0 || task_token < 0 || {no_timestamps} < 0) return -2;
    if (!tokens || capacity < required) return required;
    tokens[0] = {start};
    tokens[1] = language_token;
    tokens[2] = task_token;
    if (required == 4) tokens[3] = {no_timestamps};
    return required;
}}

{prefix}_apply_generation_policy(
    float *logits,
    int vocab_size,
    const int32_t *generated_tokens,
    int generated_count,
    int step,
    uint32_t flags) {{
    (void)generated_tokens;
    (void)generated_count;
    if (!logits || vocab_size <= 0 || step < 0) return -1;
    {reject}
    for (int i = 0; i < {len(suppress)}; ++i) {{
        const int token = g_ck_suppress_tokens[i];
        if (token >= 0 && token < vocab_size) logits[token] = -INFINITY;
    }}
    if (step == 0) {{
        for (int i = 0; i < {len(begin_suppress)}; ++i) {{
            const int token = g_ck_begin_suppress_tokens[i];
            if (token >= 0 && token < vocab_size) logits[token] = -INFINITY;
        }}
    }}
    {timestamp_mask}
    if (!(flags & CK_GENERATION_FLAG_TIMESTAMPS) && {no_timestamps} >= 0) {{
        for (int token = {no_timestamps}; token < vocab_size; ++token) {{
            logits[token] = -INFINITY;
        }}
    }}
    return 0;
}}

{eos_api}
"""


def _audio_call_expression(
    op: Dict[str, Any],
    *,
    source_overrides: Dict[str, str] | None = None,
    function_override: str | None = None,
    extra_arguments: tuple[str, ...] = (),
) -> str:
    function = str(op.get("function", "") or "").strip()
    args = op.get("args")
    if not function or not isinstance(args, list) or op.get("errors"):
        raise RuntimeError(
            "audio frontend codegen requires error-free call IR with a resolved function"
        )
    expressions = []
    for arg in args:
        if not isinstance(arg, dict) or not str(arg.get("expr", "") or "").strip():
            raise RuntimeError(
                f"audio frontend call IR for {function} has an incomplete argument"
            )
        source = str(arg.get("source", "") or "")
        expressions.append(
            (source_overrides or {}).get(source, str(arg["expr"]))
        )
    return f"{function_override or function}({', '.join([*expressions, *extra_arguments])})"


def _emit_audio_wav_entrypoint(
    ops: list[Dict[str, Any]],
    config: Dict[str, Any],
) -> str:
    by_op = {
        str(op.get("op", "")): op
        for op in ops
        if str(op.get("op", "")) in _AUDIO_FRONTEND_OPS
    }
    if not by_op:
        return ""
    if (
        _NORMALIZED_LOG_MEL_FRONTEND_OPS.issubset(by_op)
        or _MODEL_ASSET_LOG_MEL_FRONTEND_OPS.issubset(by_op)
    ):
        return _emit_normalized_log_mel_entrypoint(by_op, config)

    missing = sorted(_WHISPER_AUDIO_FRONTEND_OPS - set(by_op))
    if missing:
        raise RuntimeError(
            "audio frontend circuit did not lower every required operation: "
            + ", ".join(missing)
        )
    sample_rate = int(config.get("audio_sample_rate", 0) or 0)
    sample_extent = int(config.get("audio_sample_extent", 0) or 0)
    max_source_frames = int(config.get("audio_max_source_frames", 0) or 0)
    hop_length = int(config.get("audio_hop_length", 0) or 0)
    if min(sample_rate, sample_extent, max_source_frames, hop_length) <= 0:
        raise RuntimeError("audio frontend codegen requires explicit positive extents")

    calls = {
        name: _audio_call_expression(by_op[name])
        for name in _WHISPER_AUDIO_FRONTEND_OPS
    }
    full_feature_call = _audio_call_expression(
        by_op["audio_feature_window"],
        source_overrides={
            "runtime:audio_window_start_frame": "0",
            "dim:n_frames": "audio_feature_frame_capacity",
            "output:log_mel": "audio_features",
        },
    )
    return f"""
/* Generated from the resolved audio frontend call IR. Python must not select
 * or invoke individual frontend kernels. */
CK_EXPORT int ck_model_prepare_audio_wav_window(
    const uint8_t *audio_wav_bytes,
    size_t audio_wav_byte_count,
    int audio_window_start_frame,
    CKAudioWavInfo *audio_metadata) {{
    if (!g_model || !audio_wav_bytes || audio_wav_byte_count == 0) return -1;
    if (audio_window_start_frame < 0) return -1;
    CKModel *model = g_model;
    CKAudioWavInfo local_info;
    CKAudioWavInfo *audio_wav_info = audio_metadata ? audio_metadata : &local_info;
    float *audio_mono = (float*)(g_model->bump + A_AUDIO_SAMPLES);
    const int audio_mono_capacity = {max_source_frames};
    int audio_source_frames = {calls["audio_wav_decode"]};
    if (audio_source_frames <= 0) return -2;
    const int audio_source_rate = audio_wav_info->sample_rate;
    if (audio_window_start_frame != 0 && audio_source_rate != {sample_rate}) return -10;
    int audio_resampled_frames = audio_resampled_frame_count(
        audio_source_frames, audio_source_rate, {sample_rate});
    if (audio_resampled_frames <= 0 || audio_resampled_frames > {max_source_frames}) return -3;
    float *audio_resampled = audio_mono;
    if (audio_source_rate != {sample_rate}) {{
        audio_resampled = (float*)(g_model->bump + A_AUDIO_RESAMPLED);
        if ({calls["audio_resample"]} != 0) return -4;
    }}
    if ({calls["audio_stft_tables"]} != 0) return -6;
    if ({calls["audio_mel_filters"]} != 0) return -8;
    if (audio_wav_info->frames > {sample_extent}) {{
        if ({calls["audio_feature_window"]} <= 0) return -11;
    }} else {{
        if ({calls["audio_pad_or_truncate"]} < 0) return -5;
        if ({calls["audio_stft"]} != 0) return -7;
        if ({calls["audio_log_mel"]} != 0) return -9;
    }}
    return 0;
}}

CK_EXPORT int ck_model_run_audio_wav_window(const uint8_t *audio_wav_bytes,
                                            size_t audio_wav_byte_count,
                                            int audio_window_start_frame,
                                            CKAudioWavInfo *audio_metadata) {{
    const int status = ck_model_prepare_audio_wav_window(
        audio_wav_bytes,
        audio_wav_byte_count,
        audio_window_start_frame,
        audio_metadata);
    if (status != 0) return status;
    ck_prefill_from_embedded(g_model, {int(config.get("context_length", 0) or 0)});
    return 0;
}}

CK_EXPORT int ck_model_prepare_audio_wav_features(
    const uint8_t *audio_wav_bytes,
    size_t audio_wav_byte_count,
    float *audio_features,
    int audio_feature_frame_capacity,
    int *audio_feature_frames,
    CKAudioWavInfo *audio_metadata) {{
    if (!g_model || !audio_wav_bytes || audio_wav_byte_count == 0 ||
        !audio_features || audio_feature_frame_capacity <= 0) return -1;
    CKModel *model = g_model;
    CKAudioWavInfo local_info;
    CKAudioWavInfo *audio_wav_info = audio_metadata ? audio_metadata : &local_info;
    if (audio_wav_parse_memory(
            audio_wav_bytes, audio_wav_byte_count, audio_wav_info) != 0) return -2;
    if (audio_wav_info->sample_rate != {sample_rate}) return -10;
    const int required_frames = audio_wav_info->frames / {hop_length};
    if (required_frames <= 0 || required_frames > audio_feature_frame_capacity) return -3;
    if ({calls["audio_stft_tables"]} != 0) return -6;
    if ({calls["audio_mel_filters"]} != 0) return -8;
    const int produced_frames = {full_feature_call};
    if (produced_frames != required_frames) return -11;
    if (audio_feature_frames) *audio_feature_frames = produced_frames;
    return 0;
}}

CK_EXPORT int ck_model_run_audio_wav(const uint8_t *audio_wav_bytes,
                                     size_t audio_wav_byte_count,
                                     CKAudioWavInfo *audio_metadata) {{
    return ck_model_run_audio_wav_window(
        audio_wav_bytes, audio_wav_byte_count, 0, audio_metadata);
}}
"""


def _emit_normalized_log_mel_entrypoint(
    by_op: Dict[str, Dict[str, Any]],
    config: Dict[str, Any],
) -> str:
    sample_rate = int(config.get("audio_sample_rate", 0) or 0)
    max_source_frames = int(config.get("audio_max_source_frames", 0) or 0)
    hop_length = int(config.get("audio_hop_length", 0) or 0)
    if min(sample_rate, max_source_frames, hop_length) <= 0:
        raise RuntimeError(
            "normalized log-Mel frontend requires explicit positive extents"
        )
    normalization_frame_policy = str(
        config.get("audio_normalization_frame_policy")
        or "exclude_terminal_padding"
    )
    if normalization_frame_policy == "all_stft_frames":
        normalization_frames = "required_frames"
    elif normalization_frame_policy == "exclude_terminal_padding":
        normalization_frames = "live_frames"
    else:
        raise RuntimeError(
            "normalized log-Mel frontend has unsupported "
            f"audio_normalization_frame_policy={normalization_frame_policy!r}"
        )

    frontend_asset_policy = str(
        config.get("audio_frontend_asset_policy") or "generated_tables"
    )
    if frontend_asset_policy == "generated_tables":
        required = _NORMALIZED_LOG_MEL_FRONTEND_OPS
    elif frontend_asset_policy == "model_assets":
        required = _MODEL_ASSET_LOG_MEL_FRONTEND_OPS
    else:
        raise RuntimeError(
            "normalized log-Mel frontend has unsupported "
            f"audio_frontend_asset_policy={frontend_asset_policy!r}"
        )
    missing = sorted(required - set(by_op))
    if missing:
        raise RuntimeError(
            f"normalized log-Mel {frontend_asset_policy} frontend missing ops: "
            + ", ".join(missing)
        )
    dither_ops = _OPTIONAL_DITHER_FRONTEND_OPS & set(by_op)
    if dither_ops and dither_ops != _OPTIONAL_DITHER_FRONTEND_OPS:
        raise RuntimeError(
            "normalized log-Mel frontend must declare both random-noise and "
            "dither operations"
        )
    calls = {name: _audio_call_expression(by_op[name]) for name in required}
    prepare_window = (
        f'if ({calls["audio_hann_window"]} != 0) return -7;'
        if "audio_hann_window" in calls
        else ""
    )
    prepare_mel_filters = (
        f'if ({calls["audio_mel_filters"]} != 0) return -11;'
        if "audio_mel_filters" in calls
        else ""
    )
    preemphasis = _audio_call_expression(
        by_op["audio_preemphasis"],
        source_overrides={"dim:frames": "audio_source_frames"},
    )
    dither = ""
    if dither_ops:
        random_noise = _audio_call_expression(
            by_op["audio_torch_cpu_randn"],
            source_overrides={
                "dim:frames": "audio_source_frames",
                "dim:dither_seed": "audio_source_frames",
            },
        )
        apply_dither = _audio_call_expression(
            by_op["audio_dither"],
            source_overrides={"dim:frames": "audio_source_frames"},
        )
        dither = (
            f"if ({random_noise} != 0) return -14;\n"
            f"    if ({apply_dither} != 0) return -15;"
        )
    stft = _audio_call_expression(
        by_op["audio_stft"],
        source_overrides={
            "dim:n_samples": "audio_source_frames",
            "dim:n_frames": "required_frames",
        },
    )
    log_mel = _audio_call_expression(
        by_op["audio_log_mel"],
        source_overrides={"dim:frames": "required_frames"},
    )
    normalize = _audio_call_expression(
        by_op["audio_feature_normalize"],
        source_overrides={
            "dim:frames": normalization_frames,
            "output:output": "audio_features",
        },
    )
    return f"""
/* Generated from the resolved normalized log-Mel frontend call IR. */
CK_EXPORT int ck_model_audio_sample_rate(void) {{ return {sample_rate}; }}
CK_EXPORT int ck_model_audio_max_source_frames(void) {{ return {max_source_frames}; }}
CK_EXPORT int ck_model_audio_hop_length(void) {{ return {hop_length}; }}
CK_EXPORT int ck_model_audio_feature_channels(void) {{
    return {int(config.get("audio_feature_channels", 0) or 0)};
}}

CK_EXPORT int ck_model_prepare_audio_wav_features(
    const uint8_t *audio_wav_bytes,
    size_t audio_wav_byte_count,
    float *audio_features,
    int audio_feature_frame_capacity,
    int *audio_feature_frames,
    CKAudioWavInfo *audio_metadata) {{
    if (!g_model || !audio_wav_bytes || audio_wav_byte_count == 0 ||
        !audio_features || audio_feature_frame_capacity <= 0) return -1;
    CKModel *model = g_model;
    CKAudioWavInfo local_info;
    CKAudioWavInfo *audio_wav_info = audio_metadata ? audio_metadata : &local_info;
    if (audio_wav_parse_memory(
            audio_wav_bytes, audio_wav_byte_count, audio_wav_info) != 0) return -2;
    if (audio_wav_info->sample_rate != {sample_rate} ||
        audio_wav_info->channels != 1 || audio_wav_info->bits_per_sample != 16) return -10;
    if (audio_wav_info->frames <= 0 || audio_wav_info->frames > {max_source_frames}) return -3;
    const int required_frames = audio_wav_info->frames / {hop_length} + 1;
    const int live_frames = audio_wav_info->frames / {hop_length};
    if (live_frames <= 0 || required_frames > audio_feature_frame_capacity) return -4;

    float *audio_mono = (float*)(model->bump + A_AUDIO_SAMPLES);
    const int audio_mono_capacity = {max_source_frames};
    const int audio_window_start_frame = 0;
    const int audio_source_frames = {calls["audio_wav_decode"]};
    if (audio_source_frames != audio_wav_info->frames) return -5;
    {dither}
    if ({preemphasis} != 0) return -6;
    {prepare_window}
    if ({calls["audio_stft_tables"]} != 0) return -8;
    if ({stft} != 0) return -9;
    {prepare_mel_filters}
    if ({log_mel} != 0) return -12;
    memset(
        audio_features,
        0,
        (size_t)required_frames * (size_t){int(config.get("audio_feature_channels", 0) or 0)} * sizeof(float));
    if ({normalize} != 0) return -13;
    if (audio_feature_frames) *audio_feature_frames = required_frames;
    return 0;
}}
"""


def _emit_audio_subsampling_entrypoint(
    ops: list[Dict[str, Any]],
    config: Dict[str, Any],
) -> str:
    matches = [
        op for op in ops
        if str(op.get("op", "")) == "audio_fastconformer_subsampling"
    ]
    if not matches:
        return ""
    if len(matches) != 1:
        raise RuntimeError(
            "generated audio subsampling requires exactly one resolved operation"
        )
    call = _audio_call_expression(
        matches[0],
        source_overrides={
            "activation:features": "audio_features",
            "scratch:workspace": "workspace",
            "output:output": "audio_encoder_output",
            "scratch_size:workspace": "workspace_bytes",
            "dim:feature_frames": "audio_feature_frames",
            "dim:live_frames": "audio_feature_live_frames",
            "dim:output_capacity_frames": "output_capacity_frames",
            "runtime:audio_subsampling_output_frames": "output_frames",
        },
    )
    max_feature_frames = int(config.get("audio_feature_frames", 0) or 0)
    feature_channels = int(config.get("audio_feature_channels", 0) or 0)
    conv_channels = int(config.get("audio_subsampling_conv_channels", 0) or 0)
    hidden_size = int(config.get("hidden_size", 0) or 0)
    kernel_size = int(config.get("audio_subsampling_kernel_size", 0) or 0)
    stride = int(config.get("audio_subsampling_stride", 0) or 0)
    if min(
        max_feature_frames,
        feature_channels,
        conv_channels,
        hidden_size,
        kernel_size,
        stride,
    ) <= 0:
        raise RuntimeError(
            "generated audio subsampling requires explicit positive geometry"
        )
    provider_function = str(matches[0].get("function", "") or "")
    if provider_function == "audio_fastconformer_subsampling_pytorch_bf16_storage_workspace":
        workspace_query = (
            "audio_fastconformer_subsampling_pytorch_bf16_storage_workspace_bytes(\n"
            "        audio_feature_frames,\n"
            f"        {feature_channels},\n"
            f"        {conv_channels},\n"
            f"        {hidden_size},\n"
            f"        {kernel_size},\n"
            f"        {stride})"
        )
    else:
        workspace_query = (
            "audio_fastconformer_subsampling_workspace_bytes(\n"
            "        audio_feature_frames,\n"
            f"        {feature_channels},\n"
            f"        {conv_channels},\n"
            f"        {kernel_size},\n"
            f"        {stride})"
        )
    return f"""
CK_EXPORT size_t ck_model_audio_subsampling_workspace_bytes(
    int audio_feature_frames) {{
    return {workspace_query};
}}

CK_EXPORT int ck_model_run_audio_subsampling(
    const float *audio_features,
    int audio_feature_frames,
    int audio_feature_live_frames,
    float *audio_encoder_output,
    int output_capacity_frames,
    int *output_frames,
    void *workspace,
    size_t workspace_bytes) {{
    if (!g_model || !audio_features || !audio_encoder_output || !output_frames ||
        !workspace || audio_feature_frames <= 0 ||
        audio_feature_frames > {max_feature_frames} ||
        audio_feature_live_frames <= 0 ||
        audio_feature_live_frames > audio_feature_frames ||
        output_capacity_frames <= 0) return -1;
    CKModel *model = g_model;
    return {call};
}}
"""


def _emit_audio_fastconformer_block_entrypoint(
    ops: list[Dict[str, Any]],
    config: Dict[str, Any],
) -> str:
    matches = sorted(
        (
            op for op in ops
            if str(op.get("op", "")) == "audio_fastconformer_block"
        ),
        key=lambda op: int(op.get("layer", -1)),
    )
    if not matches:
        return ""
    layers = [int(op.get("layer", -1)) for op in matches]
    if layers != list(range(len(matches))):
        raise RuntimeError(
            "generated FastConformer blocks require contiguous zero-based layers"
        )
    max_frames = int(config.get("audio_subsampling_output_frames", 0) or 0)
    hidden_size = int(config.get("hidden_size", 0) or 0)
    intermediate_size = int(config.get("intermediate_size", 0) or 0)
    heads = int(config.get("num_attention_heads", 0) or 0)
    if min(max_frames, hidden_size, intermediate_size, heads) <= 0:
        raise RuntimeError(
            "generated FastConformer block requires explicit positive geometry"
        )
    provider_functions = {
        str(op.get("function") or op.get("impl", {}).get("function") or "")
        for op in matches
    }
    if len(provider_functions) != 1:
        raise RuntimeError(
            "generated FastConformer blocks require one provider function"
        )
    provider_function = next(iter(provider_functions))
    uses_asr_v2_bf16 = (
        provider_function ==
        "audio_fastconformer_block_pytorch_bf16_storage_workspace"
    )
    head_dim = int(config.get("head_dim", 0) or 0)
    conv_kernel_size = int(
        config.get("audio_fastconformer_conv_kernel_size", 0) or 0
    )
    if uses_asr_v2_bf16 and min(head_dim, conv_kernel_size) <= 0:
        raise RuntimeError(
            "generated BF16 FastConformer block requires head/kernel geometry"
        )
    cases = []
    for op in matches:
        layer = int(op["layer"])
        call = _audio_call_expression(
            op,
            source_overrides={
                "activation:input": "input",
                "activation:relative_positions": "relative_positions",
                "output:output": "output",
                "scratch:workspace": "workspace",
                "scratch_size:workspace": "workspace_bytes",
                "dim:frames": "frames",
            },
        )
        cases.append(f"        case {layer}: return {call};")
    switch_cases = "\n".join(cases)
    return f"""
CK_EXPORT size_t ck_model_audio_fastconformer_block_workspace_bytes(
    int frames) {{
    return {f'audio_fastconformer_block_pytorch_bf16_storage_workspace_bytes(frames, {hidden_size}, {intermediate_size}, {heads}, {head_dim}, {conv_kernel_size})' if uses_asr_v2_bf16 else f'audio_fastconformer_block_workspace_bytes(frames, {hidden_size}, {intermediate_size}, {heads})'};
}}

CK_EXPORT int ck_model_run_audio_fastconformer_block(
    int layer,
    const float *input,
    const float *relative_positions,
    int frames,
    float *output,
    void *workspace,
    size_t workspace_bytes) {{
    if (!g_model || !input || {'' if uses_asr_v2_bf16 else '!relative_positions || '}!output || !workspace ||
        layer < 0 || layer >= {len(matches)} || frames <= 0 ||
        frames > {max_frames}) return -1;
    CKModel *model = g_model;
    switch (layer) {{
{switch_cases}
        default: return -1;
    }}
}}
"""


def _emit_audio_relative_position_entrypoint(
    ops: list[Dict[str, Any]],
    config: Dict[str, Any],
) -> str:
    matches = [
        op for op in ops if str(op.get("op", "")) == "audio_relative_position"
    ]
    if not matches:
        return ""
    if len(matches) != 1:
        raise RuntimeError(
            "generated audio relative positions require exactly one resolved operation"
        )
    max_frames = int(config.get("audio_subsampling_output_frames", 0) or 0)
    hidden_size = int(config.get("hidden_size", 0) or 0)
    if max_frames <= 0 or hidden_size <= 0:
        raise RuntimeError(
            "generated audio relative positions require explicit positive geometry"
        )
    call = _audio_call_expression(
        matches[0],
        source_overrides={
            "output:output": "output",
            "dim:frames": "frames",
        },
    )
    return f"""
CK_EXPORT size_t ck_model_audio_relative_position_elements(int frames) {{
    if (frames <= 0 || frames > {max_frames}) return 0;
    return (size_t)(2 * frames - 1) * (size_t){hidden_size};
}}

CK_EXPORT int ck_model_prepare_audio_relative_positions(
    int frames,
    float *output,
    size_t output_elements) {{
    const size_t required = ck_model_audio_relative_position_elements(frames);
    if (!g_model || !output || required == 0 || output_elements < required) return -1;
    CKModel *model = g_model;
    return {call};
}}
"""


def _emit_audio_encoder_projection_entrypoint(
    ops: list[Dict[str, Any]],
    config: Dict[str, Any],
) -> str:
    matches = [
        op for op in ops if str(op.get("op", "")) == "audio_encoder_projection"
    ]
    if not matches:
        return ""
    if len(matches) != 1:
        raise RuntimeError(
            "generated audio encoder projection requires exactly one resolved operation"
        )
    max_frames = int(config.get("audio_subsampling_output_frames", 0) or 0)
    input_size = int(config.get("hidden_size", 0) or 0)
    output_size = int(config.get("audio_encoder_projection_size", 0) or 0)
    if min(max_frames, input_size, output_size) <= 0:
        raise RuntimeError(
            "generated audio encoder projection requires explicit positive geometry"
        )
    call = _audio_call_expression(
        matches[0],
        source_overrides={
            "activation:a": "input",
            "output:c": "output",
            "runtime:seq_len": "frames",
            "dim:_input_dim": str(input_size),
            "dim:_output_dim": str(output_size),
        },
    )
    return f"""
CK_EXPORT int ck_model_run_audio_encoder_projection(
    const float *input,
    int frames,
    float *output) {{
    if (!g_model || !input || !output || frames <= 0 ||
        frames > {max_frames}) return -1;
    CKModel *model = g_model;
    {call};
    return 0;
}}
"""


def _emit_audio_encoder_finalize_entrypoint(
    ops: list[Dict[str, Any]],
    config: Dict[str, Any],
) -> str:
    matches = [
        op for op in ops if str(op.get("op", "")) == "audio_encoder_finalize"
    ]
    if not matches:
        return ""
    if len(matches) != 1:
        raise RuntimeError(
            "generated audio encoder finalize requires exactly one resolved operation"
        )
    max_frames = int(config.get("audio_subsampling_output_frames", 0) or 0)
    hidden_size = int(config.get("hidden_size", 0) or 0)
    output_size = int(config.get("audio_encoder_projection_size", 0) or 0)
    if min(max_frames, hidden_size, output_size) <= 0:
        raise RuntimeError(
            "generated audio encoder finalize requires explicit positive geometry"
        )
    call = _audio_call_expression(
        matches[0],
        source_overrides={
            "activation:input": "input",
            "output:output": "output",
            "scratch:workspace": "workspace",
            "scratch_size:workspace": "workspace_bytes",
            "dim:frames": "frames",
        },
    )
    return f"""
CK_EXPORT size_t ck_model_audio_encoder_finalize_workspace_bytes(int frames) {{
    return audio_encoder_finalize_pytorch_bf16_storage_workspace_bytes(
        frames, {hidden_size}, {output_size});
}}

CK_EXPORT int ck_model_run_audio_encoder_finalize(
    const float *input,
    int frames,
    float *output,
    void *workspace,
    size_t workspace_bytes) {{
    if (!g_model || !input || !output || !workspace || frames <= 0 ||
        frames > {max_frames}) return -1;
    CKModel *model = g_model;
    return {call};
}}
"""


def _emit_audio_encoder_entrypoint(
    ops: list[Dict[str, Any]],
    config: Dict[str, Any],
) -> str:
    selected = [
        op for op in ops
        if str(op.get("op", "")) in (
            _AUDIO_SUBSAMPLING_OPS
            | _AUDIO_FASTCONFORMER_BLOCK_OPS
            | _AUDIO_ENCODER_PROJECTION_OPS
            | _AUDIO_ENCODER_FINALIZE_OPS
        )
    ]
    if not selected:
        return ""
    operation_names = [str(op.get("op", "")) for op in selected]
    has_projection = "audio_encoder_projection" in operation_names
    has_finalize = "audio_encoder_finalize" in operation_names
    if not has_projection and not has_finalize:
        return ""
    if has_projection == has_finalize:
        raise RuntimeError(
            "generated audio encoder requires exactly one terminal projection "
            "or final-norm/projection operation"
        )
    block_count = operation_names.count("audio_fastconformer_block")
    if has_finalize:
        expected = [
            "audio_fastconformer_subsampling",
            *(["audio_fastconformer_block"] * block_count),
            "audio_encoder_finalize",
        ]
        blocks = selected[1:-1]
    else:
        expected = [
            "audio_fastconformer_subsampling",
            "audio_relative_position",
            *(["audio_fastconformer_block"] * block_count),
            "audio_encoder_projection",
        ]
        blocks = selected[2:-1]
    if operation_names != expected:
        raise RuntimeError(
            "generated audio encoder operation sequence does not match its "
            "declared architecture"
        )
    layers = [int(op.get("layer", -1)) for op in blocks]
    if not blocks or layers != list(range(len(blocks))):
        raise RuntimeError(
            "generated audio encoder requires contiguous zero-based blocks"
        )
    max_feature_frames = int(config.get("audio_feature_frames", 0) or 0)
    max_encoder_frames = int(config.get("audio_subsampling_output_frames", 0) or 0)
    feature_channels = int(config.get("audio_feature_channels", 0) or 0)
    hidden_size = int(config.get("hidden_size", 0) or 0)
    projection_size = int(config.get("audio_encoder_projection_size", 0) or 0)
    if min(
        max_feature_frames,
        max_encoder_frames,
        feature_channels,
        hidden_size,
        projection_size,
    ) <= 0:
        raise RuntimeError("generated audio encoder requires explicit positive geometry")

    tap_layers = {
        name: int(config[f"audio_word_{name}_layer"])
        for name in ("timestamp", "boundary")
        if f"audio_word_{name}_layer" in config
    } if has_finalize else {}
    if any(layer not in layers for layer in tap_layers.values()):
        raise RuntimeError("audio alignment tap is outside the encoder block sequence")
    block_calls = []
    current = "hidden_a"
    other = "hidden_b"
    for layer in layers:
        relative_argument = "NULL" if has_finalize else "relative_positions"
        block_calls.append(
            f"""    status = ck_model_run_audio_fastconformer_block(
        {layer}, {current}, {relative_argument}, encoded_frames, {other},
        block_workspace, block_workspace_bytes);
    if (status != 0) return -{20 + layer};"""
        )
        for name, tap_layer in tap_layers.items():
            if layer == tap_layer:
                block_calls.append(
                    f"    if ({name}_tap) memcpy({name}_tap, {other}, "
                    f"(size_t)encoded_frames * {hidden_size}u * sizeof(float));"
                )
        current, other = other, current
    block_schedule = "\n".join(block_calls)

    relative_size_declaration = ""
    relative_workspace_reserve = ""
    relative_runtime_declarations = ""
    relative_runtime_bindings = ""
    relative_prepare = ""
    if not has_finalize:
        relative_size_declaration = f"""
    const size_t relative_bytes =
        (size_t)(2 * output_capacity_frames - 1) * (size_t){hidden_size} * sizeof(float);"""
        relative_workspace_reserve = """
        ck_audio_encoder_reserve(&offset, relative_bytes, &start) != 0 ||"""
        relative_runtime_declarations = ", relative_start"
        relative_runtime_bindings = """
    float *relative_positions = (float*)(base + relative_start);"""
        relative_prepare = """
    const size_t relative_elements =
        ck_model_audio_relative_position_elements(encoded_frames);
    if (relative_elements == 0 ||
        relative_elements > relative_bytes / sizeof(float)) return -6;
    status = ck_model_prepare_audio_relative_positions(
        encoded_frames, relative_positions, relative_elements);
    if (status != 0) return -7;"""

    terminal_size_declaration = ""
    terminal_workspace_reserve = ""
    terminal_runtime_declarations = ""
    terminal_runtime_bindings = ""
    if has_finalize:
        terminal_size_declaration = """
    const size_t terminal_workspace_bytes =
        ck_model_audio_encoder_finalize_workspace_bytes(output_capacity_frames);"""
        terminal_workspace_reserve = """
        ck_audio_encoder_reserve(&offset, terminal_workspace_bytes, &start) != 0 ||"""
        terminal_runtime_declarations = ", terminal_start"
        terminal_runtime_bindings = """
    void *terminal_workspace = base + terminal_start;"""
        terminal_call = f"""    status = ck_model_run_audio_encoder_finalize(
        {current}, encoded_frames, encoder_output,
        terminal_workspace, terminal_workspace_bytes);"""
    else:
        terminal_call = f"""    status = ck_model_run_audio_encoder_projection(
        {current}, encoded_frames, encoder_output);"""

    return f"""
static int ck_audio_encoder_reserve(
    size_t *offset, size_t bytes, size_t *start) {{
    if (!offset || !start || *offset > SIZE_MAX - 63u) return -1;
    const size_t aligned = (*offset + 63u) & ~(size_t)63u;
    if (aligned > SIZE_MAX - bytes) return -1;
    *start = aligned;
    *offset = aligned + bytes;
    return 0;
}}

CK_EXPORT int ck_model_audio_subsampling_factor(void) {{
    return {int(config.get("audio_subsampling_factor", 0) or 0)};
}}
CK_EXPORT int ck_model_audio_encoder_output_dim(void) {{
    return {projection_size};
}}
CK_EXPORT int ck_model_audio_encoder_frame_capacity(void) {{
    return {max_encoder_frames};
}}

CK_EXPORT size_t ck_model_audio_encoder_workspace_bytes(
    int audio_feature_frames,
    int output_capacity_frames) {{
    if (audio_feature_frames <= 0 || audio_feature_frames > {max_feature_frames} ||
        output_capacity_frames <= 0 || output_capacity_frames > {max_encoder_frames}) return 0;
    const size_t hidden_bytes =
        (size_t)output_capacity_frames * (size_t){hidden_size} * sizeof(float);
{relative_size_declaration}
    const size_t subsampling_bytes =
        ck_model_audio_subsampling_workspace_bytes(audio_feature_frames);
    const size_t block_bytes =
        ck_model_audio_fastconformer_block_workspace_bytes(output_capacity_frames);
{terminal_size_declaration}
    if (subsampling_bytes == 0 || block_bytes == 0{(' || terminal_workspace_bytes == 0' if has_finalize else '')}) return 0;
    size_t offset = 0, start = 0;
    if (ck_audio_encoder_reserve(&offset, subsampling_bytes, &start) != 0 ||
        ck_audio_encoder_reserve(&offset, hidden_bytes, &start) != 0 ||
        ck_audio_encoder_reserve(&offset, hidden_bytes, &start) != 0 ||
{relative_workspace_reserve}
        ck_audio_encoder_reserve(&offset, block_bytes, &start) != 0) return 0;
{('    if (ck_audio_encoder_reserve(&offset, terminal_workspace_bytes, &start) != 0) return 0;' if has_finalize else '')}
    return offset;
}}

static int ck_audio_encoder_run(
    const float *audio_features,
    int audio_feature_frames,
    int audio_feature_live_frames,
    float *encoder_output,
    int output_capacity_frames,
    int *output_frames,
    void *workspace,
    size_t workspace_bytes,
    float *timestamp_tap,
    float *boundary_tap) {{
    if (!g_model || !audio_features || !encoder_output || !output_frames ||
        !workspace || audio_feature_frames <= 0 ||
        audio_feature_frames > {max_feature_frames} ||
        audio_feature_live_frames <= 0 ||
        audio_feature_live_frames > audio_feature_frames ||
        output_capacity_frames <= 0 ||
        output_capacity_frames > {max_encoder_frames}) return -1;
    const size_t required = ck_model_audio_encoder_workspace_bytes(
        audio_feature_frames, output_capacity_frames);
    if (required == 0 || workspace_bytes < required) return -2;
    const size_t hidden_bytes =
        (size_t)output_capacity_frames * (size_t){hidden_size} * sizeof(float);
{relative_size_declaration}
    const size_t subsampling_bytes =
        ck_model_audio_subsampling_workspace_bytes(audio_feature_frames);
    const size_t block_workspace_bytes =
        ck_model_audio_fastconformer_block_workspace_bytes(output_capacity_frames);
{terminal_size_declaration}
    uint8_t *base = (uint8_t*)workspace;
    size_t offset = 0;
    size_t subsampling_start, hidden_a_start, hidden_b_start{relative_runtime_declarations}, block_start{terminal_runtime_declarations};
    if (ck_audio_encoder_reserve(&offset, subsampling_bytes, &subsampling_start) != 0 ||
        ck_audio_encoder_reserve(&offset, hidden_bytes, &hidden_a_start) != 0 ||
        ck_audio_encoder_reserve(&offset, hidden_bytes, &hidden_b_start) != 0 ||
{('        ck_audio_encoder_reserve(&offset, relative_bytes, &relative_start) != 0 ||' if not has_finalize else '')}
        ck_audio_encoder_reserve(&offset, block_workspace_bytes, &block_start) != 0 ||
{('        ck_audio_encoder_reserve(&offset, terminal_workspace_bytes, &terminal_start) != 0 ||' if has_finalize else '')}
        offset > workspace_bytes) return -3;
    void *subsampling_workspace = base + subsampling_start;
    float *hidden_a = (float*)(base + hidden_a_start);
    float *hidden_b = (float*)(base + hidden_b_start);
{relative_runtime_bindings}
    void *block_workspace = base + block_start;
{terminal_runtime_bindings}
    int encoded_frames = 0;
    int status = ck_model_run_audio_subsampling(
        audio_features, audio_feature_frames, audio_feature_live_frames,
        hidden_a, output_capacity_frames, &encoded_frames,
        subsampling_workspace, subsampling_bytes);
    if (status != 0) return -4;
    if (encoded_frames <= 0 || encoded_frames > output_capacity_frames) return -5;
{relative_prepare}
{block_schedule}
{terminal_call}
    if (status != 0) return -50;
    *output_frames = encoded_frames;
    return 0;
}}

CK_EXPORT int ck_model_run_audio_encoder(
    const float *features, int frames, int live_frames, float *output,
    int capacity, int *output_frames, void *workspace, size_t workspace_bytes) {{
    return ck_audio_encoder_run(features, frames, live_frames, output, capacity,
                                output_frames, workspace, workspace_bytes, NULL, NULL);
}}
{_emit_audio_encoder_tap_wrapper(hidden_size) if len(tap_layers) == 2 else ""}
"""


def _emit_audio_encoder_tap_wrapper(hidden_size: int) -> str:
    return f"""
CK_EXPORT int ck_model_run_audio_encoder_alignment(
    const float *features, int frames, int live_frames, float *output,
    int capacity, int *output_frames, void *workspace, size_t workspace_bytes,
    float *timestamp_tap, float *boundary_tap, size_t tap_elements) {{
    if (capacity <= 0 || (size_t)capacity > SIZE_MAX / {hidden_size}u ||
        !timestamp_tap || !boundary_tap ||
        tap_elements < (size_t)capacity * {hidden_size}u) return -1;
    return ck_audio_encoder_run(features, frames, live_frames, output, capacity,
                                output_frames, workspace, workspace_bytes,
                                timestamp_tap, boundary_tap);
}}
"""


def _emit_audio_decoder_entrypoint(
    ops: list[Dict[str, Any]],
    config: Dict[str, Any],
) -> str:
    selected = [
        op for op in ops
        if str(op.get("template_op_id", "")) == "decoder_embedding"
        or str(op.get("op", "")) in (
            _AUDIO_DECODER_BLOCK_OPS | _AUDIO_DECODER_FINALIZE_OPS
        )
    ]
    if not selected:
        return ""
    operation_names = [str(op.get("op", "")) for op in selected]
    block_count = operation_names.count("audio_transformer_decoder_block")
    expected = [
        "embedding",
        *(["audio_transformer_decoder_block"] * block_count),
        "audio_transformer_decoder_finalize",
    ]
    if operation_names != expected:
        raise RuntimeError(
            "generated audio decoder requires embedding -> contiguous blocks "
            "-> final norm/tied head"
        )
    blocks = selected[1:-1]
    layers = [int(op.get("layer", -1)) for op in blocks]
    configured_layers = int(config.get("decoder_num_layers", 0) or 0)
    if (
        not blocks
        or layers != list(range(len(blocks)))
        or len(blocks) != configured_layers
    ):
        raise RuntimeError(
            "generated audio decoder requires every contiguous zero-based block"
        )
    token_capacity = int(config.get("audio_decoder_token_capacity", 0) or 0)
    encoder_capacity = int(config.get("audio_subsampling_output_frames", 0) or 0)
    hidden_size = int(config.get("decoder_hidden_size", 0) or 0)
    intermediate_size = int(config.get("decoder_intermediate_size", 0) or 0)
    heads = int(config.get("decoder_num_heads", 0) or 0)
    kv_heads = int(config.get("decoder_num_kv_heads", 0) or 0)
    head_dim = int(config.get("decoder_head_dim", 0) or 0)
    vocab_size = int(config.get("vocab_size", 0) or 0)
    if min(
        token_capacity, encoder_capacity, hidden_size, intermediate_size,
        heads, kv_heads, head_dim, vocab_size,
    ) <= 0:
        raise RuntimeError(
            "generated audio decoder requires explicit positive geometry"
        )

    embedding_call = _audio_call_expression(
        selected[0],
        source_overrides={
            "activation:tokens": "tokens",
            "output:output": "hidden_a",
            "dim:seq_len": "token_count",
        },
    )
    block_calls = []
    current = "hidden_a"
    other = "hidden_b"
    self_elements = token_capacity * kv_heads * head_dim
    cross_elements = encoder_capacity * heads * head_dim
    layer_elements = 2 * (self_elements + cross_elements)
    provider = "audio_transformer_decoder_block_pytorch_bf16_storage"
    for op, layer in zip(blocks, layers):
        if op.get("function") != provider + "_workspace":
            raise RuntimeError("generated audio decoder cache requires the BF16 workspace provider")
        cache_base = f"(cache_values + {layer * layer_elements}u)"
        overrides = {
            "activation:input": current,
            "activation:encoder": "encoder",
            "output:output": other,
            "scratch:workspace": "block_workspace",
            "scratch_size:workspace": "block_workspace_bytes",
            "dim:tokens": "token_count",
            "dim:encoder_frames": "encoder_frames",
            "dim:position_offset": "position",
        }
        call = _audio_call_expression(
            op,
            source_overrides=overrides,
            function_override=provider + "_cached_workspace",
            extra_arguments=(
                f"{cache_base}", f"{cache_base} + {self_elements}u",
                str(token_capacity), f"{cache_base} + {2 * self_elements}u",
                f"{cache_base} + {2 * self_elements + cross_elements}u",
            ),
        )
        uncached_call = _audio_call_expression(op, source_overrides=overrides)
        block_calls.append(
            f"""    status = cache_values ? {call} : {uncached_call};
    if (status != 0) return -{20 + layer};"""
        )
        current, other = other, current
    block_schedule = "\n".join(block_calls)
    final_call = _audio_call_expression(
        selected[-1],
        source_overrides={
            "activation:input": "final_input",
            "output:logits": "logits",
            "scratch:workspace": "final_workspace",
            "scratch_size:workspace": "final_workspace_bytes",
            "dim:tokens": "final_token_count",
        },
    )

    return f"""
static int ck_audio_decoder_reserve(
    size_t *offset, size_t bytes, size_t *start) {{
    if (!offset || !start || *offset > SIZE_MAX - 63u) return -1;
    const size_t aligned = (*offset + 63u) & ~(size_t)63u;
    if (aligned > SIZE_MAX - bytes) return -1;
    *start = aligned;
    *offset = aligned + bytes;
    return 0;
}}

CK_EXPORT int ck_model_audio_decoder_token_capacity(void) {{
    return {token_capacity};
}}
CK_EXPORT int ck_model_audio_decoder_encoder_frame_capacity(void) {{
    return {encoder_capacity};
}}
CK_EXPORT int ck_model_audio_decoder_vocab_size(void) {{
    return {vocab_size};
}}

CK_EXPORT size_t ck_model_audio_decoder_workspace_bytes(
    int token_count, int encoder_frames) {{
    if (token_count <= 0 || token_count > {token_capacity} ||
        encoder_frames <= 0 || encoder_frames > {encoder_capacity}) return 0;
    if ((size_t)token_count > SIZE_MAX / (size_t){hidden_size} /
            sizeof(float)) return 0;
    const size_t hidden_bytes =
        (size_t)token_count * (size_t){hidden_size} * sizeof(float);
    const size_t block_bytes =
        audio_transformer_decoder_block_pytorch_bf16_storage_workspace_bytes(
            token_count, encoder_frames, {hidden_size}, {intermediate_size},
            {heads}, {kv_heads}, {head_dim});
    const size_t final_bytes =
        audio_encoder_finalize_pytorch_bf16_storage_workspace_bytes(
            token_count, {hidden_size}, {vocab_size});
    if (block_bytes == 0 || final_bytes == 0) return 0;
    size_t offset = 0, start = 0;
    if (ck_audio_decoder_reserve(&offset, hidden_bytes, &start) != 0 ||
        ck_audio_decoder_reserve(&offset, hidden_bytes, &start) != 0 ||
        ck_audio_decoder_reserve(&offset, block_bytes, &start) != 0 ||
        ck_audio_decoder_reserve(&offset, final_bytes, &start) != 0) return 0;
    return offset;
}}

static int ck_audio_decoder_run(
    const int32_t *tokens,
    int token_count,
    const float *encoder,
    int encoder_frames,
    float *logits,
    int logits_token_capacity,
    void *workspace,
    size_t workspace_bytes,
    int last_only, float *cache_values, int position) {{
    if (!g_model || !tokens || !encoder || !logits || !workspace ||
        token_count <= 0 || token_count > {token_capacity} ||
        encoder_frames <= 0 || encoder_frames > {encoder_capacity} ||
        logits_token_capacity < (last_only ? 1 : token_count)) return -1;
    const int history = position + token_count;
    const size_t required = ck_model_audio_decoder_workspace_bytes(history, encoder_frames);
    if (required == 0 || workspace_bytes < required) return -2;
    const size_t hidden_bytes =
        (size_t)token_count * (size_t){hidden_size} * sizeof(float);
    const size_t block_workspace_bytes =
        audio_transformer_decoder_block_pytorch_bf16_storage_workspace_bytes(
            history, encoder_frames, {hidden_size}, {intermediate_size},
            {heads}, {kv_heads}, {head_dim});
    const size_t final_workspace_bytes =
        audio_encoder_finalize_pytorch_bf16_storage_workspace_bytes(
            token_count, {hidden_size}, {vocab_size});
    uint8_t *base = (uint8_t*)workspace;
    size_t offset = 0;
    size_t hidden_a_start, hidden_b_start, block_start, final_start;
    if (ck_audio_decoder_reserve(&offset, hidden_bytes, &hidden_a_start) != 0 ||
        ck_audio_decoder_reserve(&offset, hidden_bytes, &hidden_b_start) != 0 ||
        ck_audio_decoder_reserve(
            &offset, block_workspace_bytes, &block_start) != 0 ||
        ck_audio_decoder_reserve(
            &offset, final_workspace_bytes, &final_start) != 0 ||
        offset > workspace_bytes) return -3;
    float *hidden_a = (float*)(base + hidden_a_start);
    float *hidden_b = (float*)(base + hidden_b_start);
    void *block_workspace = base + block_start;
    void *final_workspace = base + final_start;
    CKModel *model = g_model;
    {embedding_call};
    int status = 0;
{block_schedule}
    const int final_token_count = last_only ? 1 : token_count;
    const float *final_input = {current} +
        (last_only ? (size_t)(token_count - 1) * {hidden_size}u : 0u);
    status = {final_call};
    if (status != 0) return -50;
    return 0;
}}

CK_EXPORT int ck_model_run_audio_decoder(
    const int32_t *tokens, int token_count, const float *encoder, int encoder_frames,
    float *logits, int logits_token_capacity, void *workspace, size_t workspace_bytes) {{
    return ck_audio_decoder_run(tokens, token_count, encoder, encoder_frames, logits,
                                logits_token_capacity, workspace, workspace_bytes, 0, NULL, 0);
}}

CK_EXPORT int ck_model_run_audio_decoder_last(
    const int32_t *tokens, int token_count, const float *encoder, int encoder_frames,
    float *logits, int logits_token_capacity, void *workspace, size_t workspace_bytes) {{
    return ck_audio_decoder_run(tokens, token_count, encoder, encoder_frames, logits,
                                logits_token_capacity, workspace, workspace_bytes, 1, NULL, 0);
}}

typedef struct {{
    CKModel *owner;
    int position;
    int encoder_frames;
    float values[];
}} CKAudioDecoderCache;

CK_EXPORT size_t ck_model_audio_decoder_cache_bytes(void) {{
    return sizeof(CKAudioDecoderCache) + (size_t){layer_elements * block_count}u * sizeof(float);
}}

/* The caller owns cache and workspace, one pair per session. Zero-initialize
 * new cache storage and destroy it before disposing of the loaded model.
 * Prefill resets the cache for a new segment. */
CK_EXPORT int ck_model_audio_decoder_cached_prefill(
    void *cache, size_t cache_bytes, const int32_t *tokens, int token_count,
    const float *encoder, int encoder_frames, float *logits,
    void *workspace, size_t workspace_bytes) {{
    if (!cache || (uintptr_t)cache % _Alignof(CKAudioDecoderCache) ||
        cache_bytes < ck_model_audio_decoder_cache_bytes()) return -1;
    CKAudioDecoderCache *state = cache;
    state->owner = NULL;
    if (!tokens || token_count <= 0 || token_count > {token_capacity}) return -1;
    for (int i = 0; i < token_count; ++i)
        if (tokens[i] < 0 || tokens[i] >= {vocab_size}) return -1;
    int status = ck_audio_decoder_run(tokens, token_count, encoder, encoder_frames,
        logits, 1, workspace, workspace_bytes, 1, state->values, 0);
    if (status != 0) return status;
    state->owner = g_model;
    state->position = token_count;
    state->encoder_frames = encoder_frames;
    return 0;
}}

CK_EXPORT int ck_model_audio_decoder_cached_step(
    void *cache, size_t cache_bytes, int32_t token, float *logits,
    void *workspace, size_t workspace_bytes) {{
    if (!g_model || token < 0 || token >= {vocab_size} ||
        !cache || (uintptr_t)cache % _Alignof(CKAudioDecoderCache) ||
        cache_bytes < ck_model_audio_decoder_cache_bytes()) return -1;
    CKAudioDecoderCache *state = cache;
    if (state->owner != g_model || state->position <= 0 ||
        state->position >= {token_capacity}) return -1;
    /* Cross K/V are immutable after prefill. The encoder input is unused
     * on append. Supplying the cached address keeps the common ABI nonnull. */
    int status = ck_audio_decoder_run(&token, 1, state->values, state->encoder_frames,
        logits, 1, workspace, workspace_bytes, 1, state->values, state->position);
    if (status == 0) ++state->position;
    return status;
}}
"""


def _emit_audio_tdt_entrypoint(
    ops: list[Dict[str, Any]],
    config: Dict[str, Any],
) -> str:
    selected = [op for op in ops if str(op.get("op", "")) in _AUDIO_TDT_OPS]
    if not selected:
        return ""
    by_id = {str(op.get("template_op_id", "")): op for op in selected}
    expected_ids = [
        "tdt_embedding",
        "tdt_lstm_0",
        "tdt_lstm_1",
        "tdt_decoder_projection",
        "tdt_joint_add",
        "tdt_joint_relu",
        "tdt_joint_head",
        "tdt_token_argmax",
        "tdt_duration_argmax",
    ]
    if len(selected) != len(expected_ids) or set(by_id) != set(expected_ids):
        raise RuntimeError(
            "generated TDT decode requires the complete resolved prediction, joint, "
            "and token-duration selection sequence"
        )
    hidden_size = int(config.get("decoder_hidden_size", 0) or 0)
    decoder_layers = int(config.get("num_decoder_layers", 0) or 0)
    vocab_size = int(config.get("vocab_size", 0) or 0)
    blank = int(config.get("blank_token_id", -1))
    pad = int(config.get("pad_token_id", -1))
    max_symbols = int(config.get("max_symbols_per_step", 0) or 0)
    subsampling_factor = int(
        config.get("audio_subsampling_factor", 0)
        or (config.get("encoder_config") or {}).get("subsampling_factor", 0)
        or 0
    )
    durations = config.get("durations")
    if (
        hidden_size <= 0
        or decoder_layers != 2
        or vocab_size <= 0
        or blank < 0
        or pad < 0
        or max_symbols <= 0
        or subsampling_factor <= 0
        or not isinstance(durations, list)
        or not durations
        or any(not isinstance(value, int) or value < 0 for value in durations)
    ):
        raise RuntimeError("generated TDT decode requires explicit valid state geometry")
    joint_size = vocab_size + len(durations)
    configured_joint = int(config.get("audio_tdt_joint_output_size", 0) or 0)
    if configured_joint != joint_size:
        raise RuntimeError("generated TDT joint size disagrees with vocabulary and durations")

    embedding = _audio_call_expression(
        by_id["tdt_embedding"],
        source_overrides={
            "activation:tokens": "&token",
            "dim:seq_len": "1",
            "output:output": "embedding",
        },
    )
    lstm_calls = []
    for layer in range(decoder_layers):
        lstm_calls.append(
            _audio_call_expression(
                by_id[f"tdt_lstm_{layer}"],
                source_overrides={
                    "activation:input": "embedding" if layer == 0 else "lstm_0",
                    "runtime:hidden_state": f"hidden_state + {layer} * {hidden_size}",
                    "runtime:cell_state": f"cell_state + {layer} * {hidden_size}",
                    "output:output": f"lstm_{layer}",
                    "scratch:gates": "gates",
                    "scratch_size:gates": f"(size_t)(4 * {hidden_size}) * sizeof(float)",
                },
            )
        )
    projection = _audio_call_expression(
        by_id["tdt_decoder_projection"],
        source_overrides={
            "activation:a": "lstm_1",
            "output:c": "decoder_cache",
            "runtime:seq_len": "1",
        },
    )
    joint_add = _audio_call_expression(
        by_id["tdt_joint_add"],
        source_overrides={
            "activation:residual": "encoder + (size_t)frame * (size_t)" + str(hidden_size),
            "activation:branch": "decoder_cache",
            "output:output": "joint_hidden",
        },
    )
    joint_relu = _audio_call_expression(
        by_id["tdt_joint_relu"],
        source_overrides={"activation:input": "joint_hidden"},
    )
    joint_head = _audio_call_expression(
        by_id["tdt_joint_head"],
        source_overrides={
            "activation:a": "joint_hidden",
            "output:c": "logits",
            "runtime:seq_len": "1",
        },
    )
    token_argmax = _audio_call_expression(
        by_id["tdt_token_argmax"],
        source_overrides={
            "activation:values": "logits",
            "output:index": "&selected_token",
        },
    )
    duration_argmax = _audio_call_expression(
        by_id["tdt_duration_argmax"],
        source_overrides={
            "activation:values": f"logits + {vocab_size}",
            "output:index": "&selected_duration",
        },
    )
    duration_values = ", ".join(str(int(value)) for value in durations)
    return f"""
#include <limits.h>

static int ck_audio_tdt_reserve(size_t *offset, size_t bytes, size_t *start) {{
    if (!offset || !start || *offset > SIZE_MAX - 63u) return -1;
    const size_t aligned = (*offset + 63u) & ~(size_t)63u;
    if (aligned > SIZE_MAX - bytes) return -1;
    *start = aligned;
    *offset = aligned + bytes;
    return 0;
}}

CK_EXPORT size_t ck_model_audio_tdt_workspace_bytes(void) {{
    const size_t hidden_bytes = (size_t){hidden_size} * sizeof(float);
    const size_t state_bytes = (size_t){decoder_layers} * hidden_bytes;
    const size_t logits_bytes = (size_t){joint_size} * sizeof(float);
    const size_t gates_bytes = (size_t)(4 * {hidden_size}) * sizeof(float);
    size_t offset = 0, start = 0;
    if (ck_audio_tdt_reserve(&offset, state_bytes, &start) != 0 ||
        ck_audio_tdt_reserve(&offset, state_bytes, &start) != 0 ||
        ck_audio_tdt_reserve(&offset, hidden_bytes, &start) != 0 ||
        ck_audio_tdt_reserve(&offset, hidden_bytes, &start) != 0 ||
        ck_audio_tdt_reserve(&offset, hidden_bytes, &start) != 0 ||
        ck_audio_tdt_reserve(&offset, hidden_bytes, &start) != 0 ||
        ck_audio_tdt_reserve(&offset, hidden_bytes, &start) != 0 ||
        ck_audio_tdt_reserve(&offset, logits_bytes, &start) != 0 ||
        ck_audio_tdt_reserve(&offset, gates_bytes, &start) != 0) return 0;
    return offset;
}}

CK_EXPORT int ck_model_audio_blank_token_id(void) {{ return {blank}; }}
CK_EXPORT int ck_model_audio_pad_token_id(void) {{ return {pad}; }}
CK_EXPORT int ck_model_audio_frame_stride_samples(void) {{
    return {int(config.get("audio_hop_length", 0) or 0)} * {subsampling_factor};
}}

CK_EXPORT int ck_model_audio_transcription_output_capacity(
    const uint8_t *audio_wav_bytes,
    size_t audio_wav_byte_count) {{
    if (!g_model || !audio_wav_bytes || audio_wav_byte_count == 0) return 0;
    CKAudioWavInfo info;
    if (audio_wav_parse_memory(audio_wav_bytes, audio_wav_byte_count, &info) != 0 ||
        info.sample_rate != {int(config.get("audio_sample_rate", 0) or 0)} ||
        info.channels != 1 || info.bits_per_sample != 16 || info.frames <= 0 ||
        info.frames > {int(config.get("audio_max_source_frames", 0) or 0)}) return 0;
    const int feature_frames = info.frames / {int(config.get("audio_hop_length", 0) or 0)} + 1;
    const int encoder_capacity =
        (feature_frames + {subsampling_factor} - 1) / {subsampling_factor};
    if (encoder_capacity <= 0 ||
        encoder_capacity > {int(config.get("audio_subsampling_output_frames", 0) or 0)} ||
        encoder_capacity > (INT_MAX - 1) / {max_symbols}) return 0;
    return {max_symbols} * encoder_capacity + 1;
}}

CK_EXPORT int ck_model_run_audio_tdt_decode(
    const float *encoder,
    int encoder_frames,
    int32_t *tokens,
    int32_t *token_durations,
    int output_capacity,
    int *output_count,
    float *first_logits,
    int first_logits_capacity,
    void *workspace,
    size_t workspace_bytes) {{
    if (!g_model || !encoder || encoder_frames <= 0 || !tokens ||
        !token_durations || !output_count || !workspace) return -1;
    CKModel *model = g_model;
    if (encoder_frames > (INT_MAX - 1) / {max_symbols}) return -2;
    const int max_steps = {max_symbols} * encoder_frames;
    if (output_capacity < max_steps + 1) return -3;
    if ((first_logits && first_logits_capacity < {joint_size}) ||
        (!first_logits && first_logits_capacity != 0)) return -4;
    const size_t required = ck_model_audio_tdt_workspace_bytes();
    if (required == 0 || workspace_bytes < required) return -5;
    const size_t hidden_bytes = (size_t){hidden_size} * sizeof(float);
    const size_t state_bytes = (size_t){decoder_layers} * hidden_bytes;
    const size_t logits_bytes = (size_t){joint_size} * sizeof(float);
    const size_t gates_bytes = (size_t)(4 * {hidden_size}) * sizeof(float);
    uint8_t *base = (uint8_t *)workspace;
    size_t offset = 0;
    size_t hidden_start, cell_start, embedding_start, lstm0_start, lstm1_start;
    size_t decoder_start, joint_start, logits_start, gates_start;
    if (ck_audio_tdt_reserve(&offset, state_bytes, &hidden_start) != 0 ||
        ck_audio_tdt_reserve(&offset, state_bytes, &cell_start) != 0 ||
        ck_audio_tdt_reserve(&offset, hidden_bytes, &embedding_start) != 0 ||
        ck_audio_tdt_reserve(&offset, hidden_bytes, &lstm0_start) != 0 ||
        ck_audio_tdt_reserve(&offset, hidden_bytes, &lstm1_start) != 0 ||
        ck_audio_tdt_reserve(&offset, hidden_bytes, &decoder_start) != 0 ||
        ck_audio_tdt_reserve(&offset, hidden_bytes, &joint_start) != 0 ||
        ck_audio_tdt_reserve(&offset, logits_bytes, &logits_start) != 0 ||
        ck_audio_tdt_reserve(&offset, gates_bytes, &gates_start) != 0 ||
        offset > workspace_bytes) return -6;
    float *hidden_state = (float *)(base + hidden_start);
    float *cell_state = (float *)(base + cell_start);
    float *embedding = (float *)(base + embedding_start);
    float *lstm_0 = (float *)(base + lstm0_start);
    float *lstm_1 = (float *)(base + lstm1_start);
    float *decoder_cache = (float *)(base + decoder_start);
    float *joint_hidden = (float *)(base + joint_start);
    float *logits = (float *)(base + logits_start);
    float *gates = (float *)(base + gates_start);
    memset(hidden_state, 0, state_bytes);
    memset(cell_state, 0, state_bytes);
    static const int ck_tdt_durations[{len(durations)}] = {{{duration_values}}};
    int token = {blank};
    int frame = 0;
    int count = 1;
    int decoder_cache_valid = 0;
    tokens[0] = {blank};
    token_durations[0] = 0;
    while (frame < encoder_frames && count <= max_steps) {{
        if (!decoder_cache_valid || token != {blank}) {{
            {embedding};
            if ({lstm_calls[0]} != 0) return -10;
            if ({lstm_calls[1]} != 0) return -11;
            {projection};
            decoder_cache_valid = 1;
        }}
        if ({joint_add} != 0) return -12;
        {joint_relu};
        {joint_head};
        if (first_logits && count == 1) memcpy(first_logits, logits, logits_bytes);
        int selected_token = -1;
        int selected_duration = -1;
        if ({token_argmax} != 0) return -13;
        if ({duration_argmax} != 0) return -14;
        if (selected_token < 0 || selected_token >= {vocab_size} ||
            selected_duration < 0 || selected_duration >= {len(durations)}) return -15;
        token = selected_token;
        int duration = ck_tdt_durations[selected_duration];
        if (token == {blank} && duration == 0) duration = 1;
        tokens[count] = (int32_t)token;
        token_durations[count] = (int32_t)duration;
        count++;
        frame += duration;
    }}
    if (frame < encoder_frames) return -16;
    *output_count = count;
    return 0;
}}

CK_EXPORT size_t ck_model_audio_transcription_workspace_bytes(
    const uint8_t *audio_wav_bytes,
    size_t audio_wav_byte_count,
    int output_capacity) {{
    if (!g_model || !audio_wav_bytes || audio_wav_byte_count == 0) return 0;
    CKAudioWavInfo info;
    if (audio_wav_parse_memory(audio_wav_bytes, audio_wav_byte_count, &info) != 0 ||
        info.sample_rate != {int(config.get("audio_sample_rate", 0) or 0)} ||
        info.channels != 1 || info.bits_per_sample != 16 || info.frames <= 0 ||
        info.frames > {int(config.get("audio_max_source_frames", 0) or 0)}) return 0;
    const int required_output = ck_model_audio_transcription_output_capacity(
        audio_wav_bytes, audio_wav_byte_count);
    if (required_output <= 0 || output_capacity < required_output) return 0;
    const int feature_frames = info.frames / {int(config.get("audio_hop_length", 0) or 0)} + 1;
    const int encoder_capacity =
        (feature_frames + {subsampling_factor} - 1) / {subsampling_factor};
    const size_t feature_bytes = (size_t)feature_frames *
        (size_t){int(config.get("audio_feature_channels", 0) or 0)} * sizeof(float);
    const size_t encoder_bytes = (size_t)encoder_capacity * (size_t){hidden_size} * sizeof(float);
    const size_t encoder_workspace = ck_model_audio_encoder_workspace_bytes(
        feature_frames, encoder_capacity);
    const size_t tdt_workspace = ck_model_audio_tdt_workspace_bytes();
    if (encoder_workspace == 0 || tdt_workspace == 0) return 0;
    size_t offset = 0, start = 0;
    if (ck_audio_tdt_reserve(&offset, feature_bytes, &start) != 0 ||
        ck_audio_tdt_reserve(&offset, encoder_bytes, &start) != 0 ||
        ck_audio_tdt_reserve(&offset, encoder_workspace, &start) != 0 ||
        ck_audio_tdt_reserve(&offset, tdt_workspace, &start) != 0) return 0;
    return offset;
}}

CK_EXPORT int ck_model_transcribe_audio_wav(
    const uint8_t *audio_wav_bytes,
    size_t audio_wav_byte_count,
    int32_t *tokens,
    int32_t *token_durations,
    int output_capacity,
    int *output_count,
    void *workspace,
    size_t workspace_bytes) {{
    if (!audio_wav_bytes || !tokens || !token_durations || !output_count || !workspace) return -1;
    const size_t required = ck_model_audio_transcription_workspace_bytes(
        audio_wav_bytes, audio_wav_byte_count, output_capacity);
    if (required == 0 || workspace_bytes < required) return -2;
    CKAudioWavInfo info;
    if (audio_wav_parse_memory(audio_wav_bytes, audio_wav_byte_count, &info) != 0) return -3;
    const int feature_capacity = info.frames / {int(config.get("audio_hop_length", 0) or 0)} + 1;
    const int encoder_capacity =
        (feature_capacity + {subsampling_factor} - 1) / {subsampling_factor};
    const size_t feature_bytes = (size_t)feature_capacity *
        (size_t){int(config.get("audio_feature_channels", 0) or 0)} * sizeof(float);
    const size_t encoder_bytes = (size_t)encoder_capacity * (size_t){hidden_size} * sizeof(float);
    const size_t encoder_workspace_bytes = ck_model_audio_encoder_workspace_bytes(
        feature_capacity, encoder_capacity);
    const size_t tdt_workspace_bytes = ck_model_audio_tdt_workspace_bytes();
    uint8_t *base = (uint8_t *)workspace;
    size_t offset = 0;
    size_t feature_start, encoder_start, encoder_workspace_start, tdt_workspace_start;
    if (ck_audio_tdt_reserve(&offset, feature_bytes, &feature_start) != 0 ||
        ck_audio_tdt_reserve(&offset, encoder_bytes, &encoder_start) != 0 ||
        ck_audio_tdt_reserve(&offset, encoder_workspace_bytes, &encoder_workspace_start) != 0 ||
        ck_audio_tdt_reserve(&offset, tdt_workspace_bytes, &tdt_workspace_start) != 0 ||
        offset > workspace_bytes) return -4;
    float *features = (float *)(base + feature_start);
    float *encoder = (float *)(base + encoder_start);
    int feature_frames = 0;
    if (ck_model_prepare_audio_wav_features(
            audio_wav_bytes, audio_wav_byte_count, features, feature_capacity,
            &feature_frames, &info) != 0) return -5;
    const int live_frames = info.frames / {int(config.get("audio_hop_length", 0) or 0)};
    int encoder_frames = 0;
    if (ck_model_run_audio_encoder(
            features, feature_frames, live_frames, encoder, encoder_capacity,
            &encoder_frames, base + encoder_workspace_start,
            encoder_workspace_bytes) != 0) return -6;
    return ck_model_run_audio_tdt_decode(
        encoder, encoder_frames, tokens, token_durations, output_capacity,
        output_count, NULL, 0, base + tdt_workspace_start, tdt_workspace_bytes);
}}
"""


def _patch_codegen_config(obj: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(obj)
    cfg = dict(out.get("config", {}) or {})
    if "vocab_size" not in cfg and "n_vocab" not in cfg:
        cfg["vocab_size"] = 1
        cfg["n_vocab"] = 1
        cfg["_v8_codegen_default_vocab"] = True
    out["config"] = cfg
    return out


def _granular_cutpoint_report(ir_obj: Dict[str, Any], layout_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Describe generated stop points without making model-specific assumptions.

    codegen_core_v8 emits `if (stop_seq == <op index>) return;` after most
    operations. The parity harness uses this metadata to turn a layer-level
    request into the concrete CK_STOP_OP index used by generated C.
    """
    ops = ir_obj.get("operations", [])
    if not isinstance(ops, list):
        ops = []
    cutpoints = []
    for index, op in enumerate(ops):
        if not isinstance(op, dict):
            continue
        try:
            layer = int(op.get("layer", -1) if op.get("layer", -1) is not None else -1)
        except (TypeError, ValueError):
            layer = -1
        cutpoints.append(
            {
                "index": int(index),
                "layer": layer,
                "op": str(op.get("op") or op.get("name") or op.get("type") or ""),
                "function": str(op.get("function") or op.get("kernel") or op.get("kernel_fn") or ""),
                "section": str(op.get("section") or ""),
            }
        )
    return {
        "schema": "ck.v8.granular_codegen.v1",
        "mode": str(ir_obj.get("mode") or layout_obj.get("mode") or ""),
        "model": str((ir_obj.get("config") or {}).get("model") or (layout_obj.get("config") or {}).get("model") or ""),
        "cutpoints": cutpoints,
    }


def _inject_vision_only_fallbacks(code: str, layout_obj: Dict[str, Any]) -> str:
    act_buffers = (layout_obj.get("memory", {}) or {}).get("activations", {}).get("buffers", []) or []
    present = {str(buf.get("name", "")) for buf in act_buffers}
    fallback_defs = []
    for name in ("kv_cache", "rope_cache", "logits"):
        if name not in present:
            macro = f"A_{name.upper()}"
            fallback_defs.append(
                f"#ifndef {macro}\n#define {macro} 0\n#endif"
            )
    if not fallback_defs:
        return code

    block = "/* v8 vision-only fallback macros */\n" + "\n".join(fallback_defs) + "\n"
    insert_after = "#include <math.h>"
    if insert_after in code:
        return code.replace(insert_after, insert_after + "\n\n" + block, 1)
    return block + "\n" + code


def _inject_strict_vision_encoder_oracle(code: str, layout_obj: Dict[str, Any]) -> str:
    act_buffers = (layout_obj.get("memory", {}) or {}).get("activations", {}).get("buffers", []) or []
    by_name = {str(buf.get("name", "")): buf for buf in act_buffers}
    image_buf = by_name.get("image_input")
    bridge = resolve_vision_bridge_contract(layout_obj, by_name)
    target_name = str(bridge.get("fallback_buffer_name", "vision_output"))
    output_buf = by_name.get(target_name)
    if not image_buf or not output_buf or bridge["storage_dtype"] != "fp32":
        return code

    cfg = dict(layout_obj.get("config", {}) or {})
    image_h = int(cfg.get("image_size", 0) or 0)
    image_w = int(cfg.get("image_size", 0) or 0)
    if image_h <= 0 or image_w <= 0:
        return code

    image_elems = int(image_buf.get("size_bytes", image_buf.get("size", 0)) or 0) // 4
    output_elems = int(bridge.get("used_nbytes", 0) or 0) // 4
    pixel_count = image_h * image_w
    if pixel_count <= 0 or image_elems <= 0 or output_elems <= 0:
        return code
    if image_elems % pixel_count != 0:
        return code

    channels = image_elems // pixel_count
    if channels <= 0:
        return code

    target_macro = f"A_{target_name.upper()}"
    block = f"""    {{
        const char *strict_mtmd_oracle_env = getenv("CK_STRICT_MTMD_CLIP_ORACLE");
        int strict_mtmd_oracle = strict_mtmd_oracle_env ? (atoi(strict_mtmd_oracle_env) != 0) : 0;
        if (strict_mtmd_oracle && ck_strict_parity_enabled()) {{
            if (ck_strict_mtmd_clip_encode_planar_f32(
                    (const float*)(MEM + A_IMAGE_INPUT),
                    {channels},
                    {image_h},
                    {image_w},
                    (float*)(MEM + {target_macro}),
                    {output_elems})) {{
                model->pos++;
                return;
            }}
        }}
    }}
"""

    token_store_pat = re.compile(
        r"(    /\* Store token at offset [^\n]+\n"
        r"    \*\(int32_t\*\)\([^\n]+\) = token;\n)"
    )
    return token_store_pat.sub(r"\1\n" + block + "\n", code, count=1)


def _inject_activation_lookup_api(
    code: str, layout_obj: Dict[str, Any], *, sequence_switch: bool = False,
    sequence_recurrent: bool = False,
) -> str:
    act_buffers = (layout_obj.get("memory", {}) or {}).get("activations", {}).get("buffers", []) or []
    if not act_buffers:
        return code

    memory = layout_obj.get("memory", {}) or {}
    weights = memory.get("weights", {}) or {}
    arena = memory.get("arena", {}) or {}
    activation_base = int(
        arena.get(
            "activations_base",
            int(weights.get("base_offset", 0) or 0) + int(weights.get("size", 0) or 0),
        )
    )
    by_name = {str(buf.get("name", "")): buf for buf in act_buffers}
    bridge = resolve_vision_bridge_contract(layout_obj, by_name)

    cases = []
    for buf in act_buffers:
        name = str(buf.get("name", "") or "")
        if not name:
            continue
        runtime_offset = activation_base + int(buf.get("offset", 0) or 0)
        size_bytes = int(buf.get("size_bytes", buf.get("size", 0)) or 0)
        c_name = json.dumps(name)
        cases.append(
            "    if (strcmp(name, {name}) == 0) {{\n"
            "        if (offset_out) *offset_out = (size_t){offset};\n"
            "        if (size_out) *size_out = (size_t){size};\n"
            "        return 1;\n"
            "    }}".format(name=c_name, offset=runtime_offset, size=size_bytes)
        )
    bridge_name = str(bridge.get("named_activation") or "")
    fallback_name = str(bridge.get("fallback_buffer_name") or "")
    fallback_buf = by_name.get(fallback_name)
    bridge_size = int(bridge.get("used_nbytes", 0) or 0)
    if bridge_name and fallback_buf and bridge_size > 0 and bridge_name not in by_name:
        runtime_offset = activation_base + int(fallback_buf.get("offset", 0) or 0)
        c_name = json.dumps(bridge_name)
        cases.append(
            "    if (strcmp(name, {name}) == 0) {{\n"
            "        if (offset_out) *offset_out = (size_t){offset};\n"
            "        if (size_out) *size_out = (size_t){size};\n"
            "        return 1;\n"
            "    }}".format(name=c_name, offset=runtime_offset, size=bridge_size)
        )
    if not cases:
        return code

    state_pointers = (("kv_cache", "kv_cache"),) if sequence_switch else ()
    if sequence_recurrent:
        state_pointers += (("recurrent_conv_state", "recurrent_conv_state"),
                           ("recurrent_ssm_state", "recurrent_ssm_state"))
    state_offset_guard = "".join(
        f'    if (g_model && name && strcmp(name, "{name}") == 0 && '
        f'g_model->{member} != (float *)(g_model->bump + A_{name.upper()})) return -1;\n'
        for name, member in state_pointers
    )
    state_pointer_guard = "".join(
        f'    if (name && strcmp(name, "{name}") == 0) '
        f'return (uintptr_t)g_model->{member};\n'
        for name, member in state_pointers
    )
    block = """/* v8 activation lookup helpers for external hosts */
static int ck_lookup_named_activation_info(const char *name, size_t *offset_out, size_t *size_out) {
    if (!name) return 0;
{cases}
    return 0;
}

CK_EXPORT intptr_t ck_model_get_named_activation_runtime_offset(const char *name) {
    size_t offset = 0;
{state_offset_guard}
    if (!ck_lookup_named_activation_info(name, &offset, NULL)) return -1;
    return (intptr_t)offset;
}

CK_EXPORT intptr_t ck_model_get_named_activation_nbytes(const char *name) {
    size_t size = 0;
    if (!ck_lookup_named_activation_info(name, NULL, &size)) return -1;
    return (intptr_t)size;
}

CK_EXPORT uintptr_t ck_model_get_named_activation_ptr(const char *name) {
    size_t offset = 0;
    if (!g_model) return (uintptr_t)0;
{state_pointer_guard}
    if (!ck_lookup_named_activation_info(name, &offset, NULL)) return (uintptr_t)0;
    return (uintptr_t)(g_model->bump + offset);
}
""".replace("{cases}", "\n".join(cases)).replace(
        "{state_offset_guard}", state_offset_guard
    ).replace("{state_pointer_guard}", state_pointer_guard)
    return code + "\n\n" + block


def _inject_missing_rope_init(
    code: str,
    layout_obj: Dict[str, Any],
    init_call_obj: Dict[str, Any] | None,
) -> str:
    if init_call_obj is not None:
        return code
    if "rope_precompute_cache(" in code:
        return code

    act_buffers = (layout_obj.get("memory", {}) or {}).get("activations", {}).get("buffers", []) or []
    present = {str(buf.get("name", "")) for buf in act_buffers}
    if "rope_cache" not in present:
        return code

    cfg = dict(layout_obj.get("config", {}) or {})
    if not bool(cfg.get("_template_uses_rope")) and "rope_theta" not in cfg:
        return code

    rope_scaling_type_value = str(cfg.get("rope_scaling_type", "none")).strip().lower()
    rope_layout = str(cfg.get("rope_layout", "")).strip().lower()
    if rope_scaling_type_value == "yarn" or "yarn" in rope_layout:
        raise RuntimeError(
            "YaRN RoPE initialization requires a resolved init_call.json provider; "
            "the standard RoPE fallback is not numerically compatible"
        )

    rope_theta = float(cfg.get("rope_theta", 0.0) or 0.0)
    rotary_dim = int(cfg.get("rotary_dim", cfg.get("head_dim", 0)) or 0)
    rope_scaling_type = json.dumps(str(cfg.get("rope_scaling_type", "none")))
    rope_scaling_factor = float(cfg.get("rope_scaling_factor", 1.0) or 1.0)
    if rope_theta <= 0.0 or rotary_dim <= 0:
        return code

    init_block = f"""    /* v8 fallback: precompute RoPE cache when init_call.json was not provided */
    rope_precompute_cache(
        (float*)(g_model->bump + A_ROPE_CACHE),
        (float*)(g_model->bump + A_ROPE_CACHE) + MAX_SEQ_LEN * ROTARY_DIM / 2,
        MAX_SEQ_LEN,
        HEAD_DIM,
        {rope_theta}f,
        ROTARY_DIM,
        {rope_scaling_type},
        {rope_scaling_factor}f
    );"""

    placeholder = "    /* No pre-weights init ops */"
    if placeholder in code:
        return code.replace(placeholder, init_block, 1)

    do_init = _extract_c_function(code, "static int do_init(void) {")
    if do_init is None:
        return code
    start, end, src = do_init
    needle = "    return 0;"
    if needle not in src:
        return code
    patched = src.replace(needle, init_block + "\n\n" + needle, 1)
    return code[:start] + patched + code[end:]


def _normalize_prefill_for_decode_layout(
    prefill_obj: Dict[str, Any] | None,
    layout_obj: Dict[str, Any],
) -> Dict[str, Any] | None:
    """Align appended prefill code with the target decode runtime layout.

    v8 appends a prefill entrypoint into the decode runtime C file. That means
    the prefill code must obey the decode runtime's activation layout, not the
    standalone prefill lowering defaults. In particular, decode runtimes often
    expose last-only logits storage `[1, vocab]`, while standalone prefill IR
    may request full `[T, vocab]` logits plus a `copy_last_logits` fixup.
    Emitting that full logits GEMM into the decode layout overruns A_LOGITS.
    """
    if prefill_obj is None:
        return None

    out = dict(prefill_obj)
    cfg = dict(out.get("config", {}) or {})
    layout_cfg = dict(layout_obj.get("config", {}) or {})
    decode_logits_layout = str(layout_cfg.get("logits_layout", cfg.get("logits_layout", "auto"))).lower()
    if decode_logits_layout != "last":
        return out

    cfg["logits_layout"] = "last"
    out["config"] = cfg

    ops = out.get("operations", [])
    if isinstance(ops, list):
        out["operations"] = [
            op for op in ops
            if str((op or {}).get("op", "")) != "copy_last_logits"
        ]
    return out


def _build_hybrid_decode_prefill_layout(
    decode_layout_obj: Dict[str, Any],
    prefill_layout_obj: Dict[str, Any] | None,
) -> Dict[str, Any]:
    """Select one fail-closed activation layout for the combined runtime."""
    if prefill_layout_obj is None:
        return decode_layout_obj

    out = codegen_core_v8._select_combined_runtime_layout(
        decode_layout_obj,
        prefill_layout_obj,
    )
    out["mode"] = decode_layout_obj.get("mode", out.get("mode", "decode"))

    out_cfg = dict(out.get("config", {}) or {})
    decode_cfg = dict(decode_layout_obj.get("config", {}) or {})
    out_cfg.update(decode_cfg)
    if "logits_layout" not in decode_cfg:
        out_cfg["logits_layout"] = str(out_cfg.get("logits_layout", "last")).lower()
    out["config"] = out_cfg

    decode_memory = dict(decode_layout_obj.get("memory", {}) or {})
    out_memory = dict(out.get("memory", {}) or {})
    if decode_memory.get("weights"):
        out_memory["weights"] = decode_memory["weights"]
    out["memory"] = out_memory
    return out


def _uses_generated_batched_prefill(
    ir_obj: Dict[str, Any],
    prefill_obj: Dict[str, Any] | None = None,
) -> bool:
    """Return whether the supplied prefill contract permits generated prefill."""
    policy_source = prefill_obj if prefill_obj is not None else ir_obj
    scope = str(
        (policy_source.get("config") or {}).get("artifact_scope") or ""
    ).strip().lower()
    if scope in {"audio_frontend", "audio_subsampling"}:
        return False
    policy = str(
        (policy_source.get("config") or {}).get("prefill_policy") or ""
    ).strip().lower()
    return policy not in {"sequential_decode", "decode"}


def _prefill_row_group_alignment(ops: list[Dict[str, Any]]) -> int:
    """Resolve the selected providers' external-append boundary."""
    groups = []
    for op in ops:
        value = op.get("prefill_row_group")
        if value is None:
            continue
        if type(value) is not int or value < 1:
            raise RuntimeError("invalid selected prefill row group")
        groups.append(value)
    return math.lcm(*groups) if groups else 1


def _resident_append_alignment(ops: list[Dict[str, Any]]) -> int:
    """Intersect prior-cache phases with every selected projection row group."""
    phases = [_prefill_row_group_alignment(ops)]
    for op in ops:
        if op.get("prefill_history_scope") == "current_chunk":
            raise RuntimeError("resident append requires prior-cache attention")
        if (op.get("op") not in {"attn", "attention"} and
                not any(k in op for k in ("prefill_append_alignment",
                                          "prefill_resident_alignment",
                                          "prefill_history_scope"))):
            continue
        phase = op.get("prefill_resident_alignment")
        ordinary = op.get("prefill_append_alignment")
        minimum = op.get("prefill_append_min_prefix")
        if (op.get("prefill_history_scope") != "prior_cache" or
                any(type(n) is not int or n < 1 for n in (ordinary, phase, minimum))
                or ordinary % phase):
            raise RuntimeError("missing or invalid resident append phase contract")
        phases.append(phase)
    if len(phases) == 1:
        raise RuntimeError("resident append needs a prior-cache provider")
    return math.lcm(*phases)


def _prefill_phase_decode_ops(
    decode_ops: list[Dict[str, Any]],
    prefill_ops: list[Dict[str, Any]],
    *,
    tail_reduction: bool = False,
) -> list[Dict[str, Any]] | None:
    """Derive a complete decode step with map-declared prefill arithmetic.

    Selected attention and row-projection functions may change when their
    maps prove the prefill arithmetic. Missing declarations retain the
    history-safe ordinary decode fallback.
    """
    def key(op: Dict[str, Any]) -> tuple[int, str, int]:
        return (int(op.get("layer", -1)), str(op.get("op", "")),
                int(op.get("instance", 0) or 0))

    def attention(op: Dict[str, Any]) -> bool:
        return str(op.get("op", "")) in {
            "attn", "attn_sliding", "mla_attention",
        } or str(op.get("op", "")).startswith("attention")

    prefill_attention = [op for op in prefill_ops if attention(op)]
    decode_attention = [op for op in decode_ops if attention(op)]
    if not prefill_attention or len(prefill_attention) != len(decode_attention):
        return None
    prefill_by_key = {key(op): op for op in prefill_attention}
    if len(prefill_by_key) != len(prefill_attention):
        return None
    transformed = []
    for op in decode_ops:
        replacement = dict(op)
        if attention(op):
            source = prefill_by_key.get(key(op))
            alternate = op.get("prefill_continuation")
            if source is None or source.get("prefill_history_scope") != "current_chunk":
                return None
            if alternate is None:
                return None
            selected_group = ((op.get("resolved_execution") or {}).get(
                "provider_selection") or {}).get("equivalence_group")
            prefill_group = ((source.get("resolved_execution") or {}).get(
                "provider_selection") or {}).get("equivalence_group")
            if (not isinstance(alternate, dict) or not selected_group or
                    selected_group != prefill_group or
                    alternate.get("reduction_order") !=
                    source.get("numerical_reduction_order")):
                raise RuntimeError(
                    "prefill continuation arithmetic does not match the "
                    f"selected prefill provider at {key(op)!r}"
                )
            replacement["function"] = alternate["function"]
        elif (alternate := op.get("prefill_continuation")) is not None:
            sources = [candidate for candidate in prefill_ops
                       if key(candidate) == key(op)]
            if len(sources) != 1 or not isinstance(alternate, dict):
                raise RuntimeError(
                    f"prefill continuation projection has no unique source at {key(op)!r}"
                )
            source = sources[0]
            source_abi = source.get("call_abi") or {}
            if (source_abi.get("kernel_id") != alternate.get("prefill_kernel_id") or
                    source.get("prefill_row_reduction") !=
                    alternate.get("reduction_order")):
                raise RuntimeError(
                    f"prefill continuation projection provider mismatch at {key(op)!r}"
                )

            def argument_expr(operation: Dict[str, Any], name: str) -> str | None:
                return next((str(arg.get("expr")) for arg in operation.get("args", [])
                             if arg.get("name") == name), None)

            def weight_refs(operation: Dict[str, Any]) -> set[str]:
                return {str(arg["weight_ref"]) for arg in operation.get("args", [])
                        if arg.get("weight_ref") and
                        arg.get("source") == "weight:_first_weight"}

            def activation_base(operation: Dict[str, Any], name: str) -> str | None:
                argument = next((arg for arg in operation.get("args", [])
                                 if arg.get("name") == name), None)
                if not isinstance(argument, dict):
                    return None
                expression = str(argument.get("expr") or "")
                if not re.fullmatch(
                        r"\([^()]+\)\(model->bump \+ [A-Z][A-Z0-9_]*\)",
                        expression):
                    return None
                return str(argument.get("buffer_ref") or "") or None

            bias = next((arg for arg in source.get("args", [])
                         if arg.get("name") == "bias"), None)
            bias_expr = str(bias.get("expr") or "") if isinstance(bias, dict) else ""
            if bias is None or bias_expr in {"NULL", "(float*)NULL", "(const float*)NULL"}:
                bias = {"name": "bias", "expr": "NULL", "source": "literal"}
            elif (not isinstance(bias, dict) or
                  bias.get("source") != "weight_f:_bias" or
                  not bias.get("weight_ref") or
                  not re.fullmatch(
                      r"\([^()]+\)\(model->bump \+ W_[A-Z0-9_]+\)",
                      bias_expr)):
                raise RuntimeError(
                    f"prefill continuation projection bias binding mismatch at {key(op)!r}"
                )

            if (not weight_refs(op) or weight_refs(op) != weight_refs(source) or
                    [arg.get("name") for arg in op.get("args", [])] !=
                    ["y", "W", "x_q8", "M", "K"] or
                    argument_expr(op, "M") != argument_expr(source, "N") or
                    argument_expr(op, "K") != argument_expr(source, "K") or
                    not activation_base(op, "x_q8") or
                    activation_base(op, "x_q8") != activation_base(source, "A") or
                    not activation_base(op, "y") or
                    activation_base(op, "y") != activation_base(source, "C")):
                raise RuntimeError(
                    f"prefill continuation projection layout mismatch at {key(op)!r}"
                )
            if tail_reduction:
                tail_function = alternate.get("tail_function")
                if not tail_function:
                    raise RuntimeError(
                        f"prefill continuation has no declared tail provider at {key(op)!r}")
                replacement["function"] = tail_function
            else:
                replacement["function"] = alternate["function"]
            replacement["args"] = [*op["args"][:3], copy.deepcopy(bias),
                                   *op["args"][3:]]
            replacement["use_bound_linear_call"] = True
        transformed.append(replacement)
    return transformed


def _extract_c_function(code: str, signature: str) -> tuple[int, int, str] | None:
    start = code.find(signature)
    if start < 0:
        return None
    brace = code.find("{", start)
    if brace < 0:
        return None
    depth = 0
    end = -1
    for idx in range(brace, len(code)):
        ch = code[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = idx + 1
                break
    if end < 0:
        return None
    return start, end, code[start:end]


def _resolved_text_mrope_function(ir_obj: Dict[str, Any]) -> str:
    matches: list[tuple[str, str, str]] = []
    for op in list(ir_obj.get("operations") or []):
        if str(op.get("op", "")) != "rope_qk":
            continue
        resolved = op.get("resolved_contract") or {}
        semantics = resolved.get("semantics") or {}
        if semantics.get("operator_family") != "text_mrope":
            continue
        matches.append(
            (
                str(op.get("function", "") or "").strip(),
                str(resolved.get("function", "") or "").strip(),
                str(resolved.get("kernel_id", "") or "").strip(),
            )
        )
    unique = set(matches)
    if len(unique) != 1:
        raise RuntimeError(
            "multimodal decode requires exactly one resolved text_mrope provider; "
            f"got {sorted(unique)}"
        )
    function, contract_function, kernel_id = next(iter(unique))
    if not function or function != contract_function:
        raise RuntimeError(
            "text_mrope call IR function does not match its resolved contract: "
            f"call={function!r} contract={contract_function!r} kernel={kernel_id!r}"
        )
    return function


def _emit_visual_prefix_contract(config: Dict[str, Any]) -> str:
    """Attest the generated segmented entry's visual geometry to the host."""
    bridge = config.get("multimodal_bridge_contract")
    if not isinstance(bridge, dict):
        return ""
    declared = "position_policy" in bridge
    policy = bridge.get("position_policy")
    if not declared and not str(bridge.get("prefix_policy", "")).strip():
        return ""
    position_id = {
        "linear": "CK_MODEL_VISUAL_POSITION_LINEAR",
        "mrope_2d": "CK_MODEL_VISUAL_POSITION_MROPE_2D",
    }.get(policy if isinstance(policy, str) else "")
    if declared and position_id is None:
        raise ValueError(f"invalid visual position policy: {policy!r}")
    embed_dim = int(config.get("embed_dim", 0) or 0)
    layers = int(config.get("num_deepstack_layers", 0) or 0)
    width = int(config.get("input_embed_dim", 0) or 0) or embed_dim * (1 + layers)
    if embed_dim <= 0 or layers < 0 or width < embed_dim * (1 + layers) or width > 2147483647:
        raise ValueError("invalid visual prefix row width")
    code = f"\nCK_EXPORT int ck_model_get_visual_prefix_width(void) {{ return {width}; }}\n"
    if position_id:
        code += f"CK_EXPORT int ck_model_get_visual_position_policy(void) {{ return {position_id}; }}\n"
    return code


def _inject_decode_runtime_multimodal_fallback(
    code: str,
    layout_obj: Dict[str, Any],
    ir_obj: Dict[str, Any],
) -> str:
    cfg = dict(layout_obj.get("config", {}) or {})
    if str(cfg.get("logits_layout", "")).lower() != "last":
        return code

    embed_dim = int(cfg.get("embed_dim", 0) or 0)
    if embed_dim <= 0:
        return code

    bridge_contract = cfg.get("multimodal_bridge_contract")
    has_multimodal_bridge = isinstance(bridge_contract, dict) and bool(
        str(bridge_contract.get("prefix_policy", "") or "").strip()
    )
    num_deepstack_layers = int(cfg.get("num_deepstack_layers", 0) or 0) if has_multimodal_bridge else 0
    input_embed_dim = int(cfg.get("input_embed_dim", 0) or 0)
    if input_embed_dim <= 0 and embed_dim > 0 and num_deepstack_layers > 0:
        input_embed_dim = embed_dim * (1 + num_deepstack_layers)
    if input_embed_dim <= 0:
        input_embed_dim = embed_dim
    deepstack_elems = max(1, num_deepstack_layers * embed_dim)

    decode_sig = "static void ck_decode(CKModel *model, int32_t token) {"
    if "static void ck_decode_embedded(CKModel *model)" not in code:
        raise RuntimeError("missing declared embedded-input entry")

    if has_multimodal_bridge:
        text_mrope_function = _resolved_text_mrope_function(ir_obj)
        rope_wrapper = f"""static void ck_multimodal_runtime_mrope_qk(CKModel *model, float *q, float *k, int num_heads, int num_kv_heads, int num_tokens, int head_dim, int aligned_head_dim, int pos_offset, int n_dims, int section_0, int section_1, int section_2, int section_3, int n_ctx_orig, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow) {{
    if (model && model->bridge_has_explicit_positions) {{
        mrope_qk_imrope_positions(q, k, model->bridge_positions, num_heads, num_kv_heads, num_tokens, head_dim, aligned_head_dim, n_dims, section_0, section_1, section_2, section_3, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        return;
    }}
    {text_mrope_function}(q, k, num_heads, num_kv_heads, num_tokens, head_dim, aligned_head_dim, pos_offset, n_dims, section_0, section_1, section_2, section_3, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
}}
"""
        code = code.replace(decode_sig, rope_wrapper + "\n" + decode_sig, 1)
        code = code.replace(
            f"{text_mrope_function}(",
            "ck_multimodal_runtime_mrope_qk(model, ",
        )
        code = code.replace(
            "    ck_multimodal_runtime_mrope_qk(model, q, k, ",
            f"    {text_mrope_function}(q, k, ",
            1,
        )
        prefill_helper = _extract_c_function(code, "static void ck_multimodal_prefill_mrope_qk(")
        if prefill_helper is not None:
            helper_start, helper_end, helper_src = prefill_helper
            helper_patched = helper_src.replace(
                "    ck_multimodal_runtime_mrope_qk(model, q, k, ",
                f"    {text_mrope_function}(q, k, ",
                1,
            )
            code = code[:helper_start] + helper_patched + code[helper_end:]

    decode_decl = "static void ck_decode(CKModel *model, int32_t token);\n"
    if decode_decl in code and "static void ck_bridge_free(void);" not in code:
        code = code.replace(
            decode_decl,
            decode_decl + "static void ck_bridge_free(void);\n",
            1,
        )

    embed_tokens_pat = re.compile(
        r"CK_EXPORT int ck_model_embed_tokens\(const int32_t \*tokens, int count\) \{\n"
        r"[\s\S]*?\n\}\n\n/\* Forward pass \(after embed_tokens\) \*/",
        re.S,
    )
    embed_tokens_repl = """CK_EXPORT int ck_model_embed_tokens(const int32_t *tokens, int count) {
    if (!g_model || !tokens || count <= 0) return -1;
    if (ck_model_cancel_requested()) return -2;

    /* Decode-layout runtimes append prefill support, but their activations are
     * still sized for a single-token decode step. Preserve correctness by
     * replaying prompt tokens through the one-token decode path. */
    for (int i = 0; i < count; i++) {
        if (ck_model_cancel_requested()) return -2;
        ck_decode(g_model, tokens[i]);
    }
    if (ck_model_cancel_requested()) return -2;
    return 0;
}

/* Forward pass (after embed_tokens) */"""
    code, replaced = embed_tokens_pat.subn(embed_tokens_repl, code, count=1)
    if replaced != 1:
        raise RuntimeError("unable to patch ck_model_embed_tokens for decode-runtime multimodal fallback")

    free_marker = "    if (g_manifest) {\n"
    if free_marker in code and "    ck_bridge_free();\n" not in code:
        code = code.replace(free_marker, "    ck_bridge_free();\n" + free_marker, 1)

    bridge_pat = re.compile(
        r"/\* =+\n"
        r" \* MULTIMODAL BRIDGE HELPERS\n"
        r"[\s\S]*?CK_EXPORT int ck_model_forward_mixed\([^\n]*\n"
        r"[\s\S]*?\n\}\n",
        re.S,
    )
    bridge_block = f"""/* ============================================================================
 * MULTIMODAL BRIDGE HELPERS
 * ============================================================================
 * Decode-layout runtimes keep only single-token activations live. For
 * multimodal orchestration and long text prompts, stage rows out-of-band and
 * replay them through the single-token decode path.
 * ============================================================================ */
enum {{
    CK_BRIDGE_ROW_NONE = 0,
    CK_BRIDGE_ROW_EMBED = 1,
    CK_BRIDGE_ROW_TOKEN = 2,
}};

static float *g_bridge_embedding_rows = NULL;
static int g_bridge_embedding_dim = {embed_dim};
static int32_t *g_bridge_token_rows = NULL;
static uint8_t *g_bridge_row_kind = NULL;
static int g_bridge_row_capacity = 0;
static int g_bridge_prefix_start_pos = 0;
static int g_bridge_prefix_tokens = 0;
static int g_bridge_prefix_grid_x = 0;
static int g_bridge_prefix_grid_y = 0;
static int g_bridge_prefix_text_pos = 0;
static int g_bridge_deepstack_active = 0;
static float g_bridge_deepstack_slices[{deepstack_elems}] = {{0}};

static void ck_bridge_free(void) {{
    free(g_bridge_embedding_rows);
    free(g_bridge_token_rows);
    free(g_bridge_row_kind);
    g_bridge_embedding_rows = NULL;
    g_bridge_token_rows = NULL;
    g_bridge_row_kind = NULL;
    g_bridge_row_capacity = 0;
    g_bridge_embedding_dim = {embed_dim};
    g_bridge_deepstack_active = 0;
    memset(g_bridge_deepstack_slices, 0, sizeof(g_bridge_deepstack_slices));
}}

static void ck_bridge_clear_rows(void) {{
    if (g_bridge_row_kind && g_bridge_row_capacity > 0) {{
        memset(g_bridge_row_kind, 0, (size_t)g_bridge_row_capacity * sizeof(uint8_t));
    }}
    g_bridge_prefix_start_pos = 0;
    g_bridge_prefix_tokens = 0;
    g_bridge_prefix_grid_x = 0;
    g_bridge_prefix_grid_y = 0;
    g_bridge_prefix_text_pos = 0;
    g_bridge_embedding_dim = {embed_dim};
    g_bridge_deepstack_active = 0;
    memset(g_bridge_deepstack_slices, 0, sizeof(g_bridge_deepstack_slices));
}}

static int ck_bridge_ensure_capacity(int rows, int row_dim) {{
    if (row_dim < {embed_dim}) return -9;
    if (rows <= g_bridge_row_capacity && row_dim == g_bridge_embedding_dim) return 0;

    size_t old_cap = (size_t)(g_bridge_row_capacity > 0 ? g_bridge_row_capacity : 0);
    size_t new_cap = (size_t)((rows > g_bridge_row_capacity) ? rows : g_bridge_row_capacity);
    if (new_cap == 0) new_cap = (size_t)rows;
    float *new_embeddings = (float*)malloc(new_cap * (size_t)row_dim * sizeof(float));
    int32_t *new_tokens = (int32_t*)malloc(new_cap * sizeof(int32_t));
    uint8_t *new_kind = (uint8_t*)malloc(new_cap * sizeof(uint8_t));
    if (!new_embeddings || !new_tokens || !new_kind) {{
        free(new_embeddings);
        free(new_tokens);
        free(new_kind);
        return -7;
    }}
    memset(new_embeddings, 0, new_cap * (size_t)row_dim * sizeof(float));
    memset(new_tokens, 0, new_cap * sizeof(int32_t));
    memset(new_kind, 0, new_cap * sizeof(uint8_t));
    if (old_cap > 0 && g_bridge_embedding_rows) {{
        size_t copy_cap = old_cap < new_cap ? old_cap : new_cap;
        size_t copy_dim = (size_t)(g_bridge_embedding_dim < row_dim ? g_bridge_embedding_dim : row_dim);
        for (size_t i = 0; i < copy_cap; ++i) {{
            memcpy(
                new_embeddings + i * (size_t)row_dim,
                g_bridge_embedding_rows + i * (size_t)g_bridge_embedding_dim,
                copy_dim * sizeof(float)
            );
        }}
        memcpy(new_tokens, g_bridge_token_rows, copy_cap * sizeof(int32_t));
        memcpy(new_kind, g_bridge_row_kind, copy_cap * sizeof(uint8_t));
    }}
    free(g_bridge_embedding_rows);
    free(g_bridge_token_rows);
    free(g_bridge_row_kind);
    g_bridge_embedding_rows = new_embeddings;
    g_bridge_token_rows = new_tokens;
    g_bridge_row_kind = new_kind;
    g_bridge_embedding_dim = row_dim;
    g_bridge_row_capacity = (int)new_cap;
    return 0;
}}

static int ck_bridge_stage_embeddings(const float *embeddings, int count, int start_pos, int row_dim) {{
    if (!embeddings || count <= 0) return -1;
    if (start_pos < 0 || start_pos >= MAX_SEQ_LEN) return -2;
    if (count > MAX_SEQ_LEN - start_pos) {{
        count = MAX_SEQ_LEN - start_pos;
    }}
    int rc = ck_bridge_ensure_capacity(start_pos + count, row_dim);
    if (rc != 0) return rc;
    memcpy(
        g_bridge_embedding_rows + (size_t)start_pos * (size_t)row_dim,
        embeddings,
        (size_t)count * (size_t)row_dim * sizeof(float)
    );
    memset(g_bridge_token_rows + start_pos, 0, (size_t)count * sizeof(int32_t));
    memset(g_bridge_row_kind + start_pos, CK_BRIDGE_ROW_EMBED, (size_t)count * sizeof(uint8_t));
    return count;
}}

static int ck_bridge_stage_tokens(const int32_t *tokens, int count, int start_pos) {{
    if (!tokens || count <= 0) return -1;
    if (start_pos < 0 || start_pos >= MAX_SEQ_LEN) return -2;
    if (count > MAX_SEQ_LEN - start_pos) {{
        count = MAX_SEQ_LEN - start_pos;
    }}
    int rc = ck_bridge_ensure_capacity(start_pos + count, g_bridge_embedding_dim > 0 ? g_bridge_embedding_dim : {embed_dim});
    if (rc != 0) return rc;
    memcpy(g_bridge_token_rows + start_pos, tokens, (size_t)count * sizeof(int32_t));
    memset(g_bridge_row_kind + start_pos, CK_BRIDGE_ROW_TOKEN, (size_t)count * sizeof(uint8_t));
    return count;
}}

static int ck_bridge_forward_staged(CKModel *model, int total_tokens) {{
    if (!model) return -1;
    if (total_tokens <= 0) return -2;
    if (total_tokens > MAX_SEQ_LEN) {{
        total_tokens = MAX_SEQ_LEN;
    }}

    memset(model->kv_cache, 0, KV_CACHE_SIZE);
    model->pos = 0;
    model->rope_pos = 0;
    model->bridge_has_explicit_positions = 0;
    g_bridge_deepstack_active = 0;
    memset(g_bridge_deepstack_slices, 0, sizeof(g_bridge_deepstack_slices));

    float *embedded_out = (float*)(model->bump + A_EMBEDDED_INPUT);
    int32_t *token_ids = (int32_t*)(model->bump + A_TOKEN_IDS);
    const int prefix_start = g_bridge_prefix_start_pos;
    const int prefix_end = prefix_start + g_bridge_prefix_tokens;
    const int use_explicit_prefix_positions = g_bridge_prefix_tokens > 0 && g_bridge_prefix_grid_x > 0 && g_bridge_prefix_grid_y > 0;
    for (int i = 0; i < total_tokens; ++i) {{
        int kind = (i < g_bridge_row_capacity) ? (int)g_bridge_row_kind[i] : CK_BRIDGE_ROW_NONE;
        if (kind == CK_BRIDGE_ROW_EMBED) {{
            const float *row = g_bridge_embedding_rows + (size_t)i * (size_t)g_bridge_embedding_dim;
            if (use_explicit_prefix_positions && i >= prefix_start && i < prefix_end) {{
                const int local_idx = i - prefix_start;
                const int x = local_idx % g_bridge_prefix_grid_x;
                const int y = local_idx / g_bridge_prefix_grid_x;
                model->bridge_positions[0] = prefix_start;
                model->bridge_positions[1] = prefix_start + y;
                model->bridge_positions[2] = prefix_start + x;
                model->bridge_positions[3] = 0;
                model->bridge_has_explicit_positions = 1;
            }} else {{
                model->bridge_has_explicit_positions = 0;
            }}
            memcpy(
                embedded_out,
                row,
                (size_t)({embed_dim}) * sizeof(float)
            );
            g_bridge_deepstack_active = 0;
            memset(g_bridge_deepstack_slices, 0, sizeof(g_bridge_deepstack_slices));
            if ({num_deepstack_layers} > 0 && g_bridge_embedding_dim > {embed_dim}) {{
                size_t extra_floats = (size_t)(g_bridge_embedding_dim - {embed_dim});
                size_t copy_floats = extra_floats < (size_t){num_deepstack_layers * embed_dim} ? extra_floats : (size_t){num_deepstack_layers * embed_dim};
                if (copy_floats > 0) {{
                    memcpy(g_bridge_deepstack_slices, row + {embed_dim}, copy_floats * sizeof(float));
                    g_bridge_deepstack_active = 1;
                }}
            }}
            token_ids[0] = g_bridge_token_rows[i];
            ck_decode_embedded(model);
            model->bridge_has_explicit_positions = 0;
            g_bridge_deepstack_active = 0;
            memset(g_bridge_deepstack_slices, 0, sizeof(g_bridge_deepstack_slices));
            if (i + 1 == prefix_end) {{
                model->rope_pos = g_bridge_prefix_text_pos;
            }}
            continue;
        }}
        if (kind == CK_BRIDGE_ROW_TOKEN) {{
            g_bridge_deepstack_active = 0;
            memset(g_bridge_deepstack_slices, 0, sizeof(g_bridge_deepstack_slices));
            if (i == prefix_end && model->rope_pos < g_bridge_prefix_text_pos) {{
                model->rope_pos = g_bridge_prefix_text_pos;
            }}
            ck_decode(model, g_bridge_token_rows[i]);
            continue;
        }}
        return -8;
    }}
    return 0;
}}

CK_EXPORT int ck_model_write_embeddings(const float *embeddings, int count, int start_pos) {{
    return ck_bridge_stage_embeddings(embeddings, count, start_pos, {embed_dim});
}}

CK_EXPORT int ck_model_write_embeddings_ex(const float *embeddings, int count, int row_dim, int start_pos) {{
    return ck_bridge_stage_embeddings(embeddings, count, start_pos, row_dim);
}}

CK_EXPORT int ck_model_embed_tokens_at(const int32_t *tokens, int count, int start_pos) {{
    return ck_bridge_stage_tokens(tokens, count, start_pos);
}}

CK_EXPORT int ck_model_forward_from_embeddings(int total_tokens, float *output) {{
    if (!g_model) return -1;
    int rc = ck_bridge_forward_staged(g_model, total_tokens);
    if (rc != 0) return rc;
    if (output) memcpy(output, g_model->logits, VOCAB_SIZE * sizeof(float));
    return 0;
}}

CK_EXPORT int ck_model_forward_segments_grid_ex(const int32_t *tokens_before,
                                                int tokens_before_count,
                                                const float *prefix_embeddings,
                                                int prefix_tokens,
                                                int prefix_embed_dim,
                                                int prefix_grid_x,
                                                int prefix_grid_y,
                                                int prefix_text_pos,
                                                const int32_t *tokens_after,
                                                int tokens_after_count,
                                                float *output) {{
    if (!g_model) return -1;
    if (tokens_before_count < 0 || prefix_tokens < 0 || tokens_after_count < 0) return -2;
    if (tokens_before_count > 0 && !tokens_before) return -3;
    if (prefix_tokens > 0 && !prefix_embeddings) return -4;
    if (tokens_after_count > 0 && !tokens_after) return -5;
    if (prefix_tokens > 0 && prefix_embed_dim < {embed_dim}) return -6;
    if ((prefix_grid_x > 0) != (prefix_grid_y > 0)) return -7;
    if (prefix_grid_x < 0 || prefix_grid_y < 0) return -8;
    if ((prefix_grid_x > 0 || prefix_grid_y > 0) && prefix_tokens <= 0) return -9;
    if (prefix_grid_x > 0 && prefix_grid_y > 0 && prefix_grid_x * prefix_grid_y != prefix_tokens) return -10;

    const int total_tokens = tokens_before_count + prefix_tokens + tokens_after_count;
    if (total_tokens <= 0) return -11;
    if (total_tokens > MAX_SEQ_LEN) return -12;

    ck_bridge_clear_rows();
    g_bridge_prefix_start_pos = tokens_before_count;
    g_bridge_prefix_tokens = prefix_tokens;
    g_bridge_prefix_text_pos = tokens_before_count + prefix_tokens;
    if (prefix_tokens > 0) {{
        if (prefix_grid_x > 0 && prefix_grid_y > 0) {{
            g_bridge_prefix_grid_x = prefix_grid_x;
            g_bridge_prefix_grid_y = prefix_grid_y;
            g_bridge_prefix_text_pos = prefix_text_pos > 0
                ? prefix_text_pos
                : (tokens_before_count + (prefix_grid_x > prefix_grid_y ? prefix_grid_x : prefix_grid_y));
        }} else {{
            g_bridge_prefix_text_pos = prefix_text_pos > 0
                ? prefix_text_pos
                : (tokens_before_count + prefix_tokens);
        }}
    }}
    if (tokens_before_count > 0) {{
        int rc = ck_bridge_stage_tokens(tokens_before, tokens_before_count, 0);
        if (rc < 0) return rc;
    }}
    if (prefix_tokens > 0) {{
        int rc = ck_bridge_stage_embeddings(
            prefix_embeddings,
            prefix_tokens,
            tokens_before_count,
            prefix_embed_dim > 0 ? prefix_embed_dim : {embed_dim}
        );
        if (rc < 0) return rc;
    }}
    if (tokens_after_count > 0) {{
        int rc = ck_bridge_stage_tokens(tokens_after, tokens_after_count, tokens_before_count + prefix_tokens);
        if (rc < 0) return rc;
    }}
    int rc = ck_bridge_forward_staged(g_model, total_tokens);
    if (rc != 0) return rc;
    if (output) memcpy(output, g_model->logits, VOCAB_SIZE * sizeof(float));
    return 0;
}}

CK_EXPORT int ck_model_forward_mixed_grid_ex(const float *prefix_embeddings,
                                             int prefix_tokens,
                                             int prefix_embed_dim,
                                             int prefix_grid_x,
                                             int prefix_grid_y,
                                             int prefix_text_pos,
                                             const int32_t *tokens,
                                             int token_count,
                                             float *output) {{
    return ck_model_forward_segments_grid_ex(
        NULL,
        0,
        prefix_embeddings,
        prefix_tokens,
        prefix_embed_dim,
        prefix_grid_x,
        prefix_grid_y,
        prefix_text_pos,
        tokens,
        token_count,
        output
    );
}}

CK_EXPORT int ck_model_forward_mixed_ex(const float *prefix_embeddings,
                                        int prefix_tokens,
                                        int prefix_embed_dim,
                                        const int32_t *tokens,
                                        int token_count,
                                        float *output) {{
    return ck_model_forward_mixed_grid_ex(
        prefix_embeddings,
        prefix_tokens,
        prefix_embed_dim,
        0,
        0,
        0,
        tokens,
        token_count,
        output
    );
}}

CK_EXPORT int ck_model_forward_mixed(const float *prefix_embeddings,
                                     int prefix_tokens,
                                     const int32_t *tokens,
                                     int token_count,
                                     float *output) {{
    return ck_model_forward_mixed_ex(prefix_embeddings, prefix_tokens, {embed_dim}, tokens, token_count, output);
}}
"""
    code, bridge_replaced = bridge_pat.subn(bridge_block, code, count=1)
    if bridge_replaced != 1:
        raise RuntimeError("unable to replace multimodal bridge block for decode-runtime fallback")

    return code

def _inject_prefill_multimodal_bridge(
    code: str,
    ir_obj: Dict[str, Any],
    *,
    profile: bool = False,
    dump: bool = False,
) -> str:
    config = ir_obj.get("config", {})
    scope = (
        str(config.get("artifact_scope", "") or "").strip().lower()
        if isinstance(config, dict)
        else ""
    )
    if "ck_model_forward_mixed(" in code or (
        "ck_prefill_from_embedded(" in code
        and scope not in {
            "audio_frontend",
            "audio_subsampling",
            "audio_encoder_block",
            "audio_encoder",
            "audio_decoder",
            "audio_transducer",
            "audio_transcription",
        }
    ):
        return code

    ops = ir_obj.get("operations", [])
    if not isinstance(ops, list) or not isinstance(config, dict):
        return code

    encoder_ops = [
        op for op in ops
        if str(op.get("op", "")) not in (
            _AUDIO_FRONTEND_OPS
            | _AUDIO_SUBSAMPLING_OPS
            | _AUDIO_FASTCONFORMER_BLOCK_OPS
            | _AUDIO_ENCODER_PROJECTION_OPS
            | _AUDIO_ENCODER_FINALIZE_OPS
            | _AUDIO_DECODER_BLOCK_OPS
            | _AUDIO_DECODER_FINALIZE_OPS
            | _AUDIO_TDT_OPS
        )
    ]
    artifact_scope = str(config.get("artifact_scope", "") or "").strip().lower()
    embedded_prefill = ""
    if artifact_scope not in {
        "audio_frontend",
        "audio_subsampling",
        "audio_encoder_block",
        "audio_encoder",
        "audio_decoder",
        "audio_transducer",
        "audio_transcription",
    }:
        embedded_prefill = codegen_prefill_v8.emit_prefill_from_embedded_function(
            encoder_ops,
            config,
            profile=profile,
            dump=dump,
        )
    bridge_api = codegen_prefill_v8.emit_multimodal_bridge_api(ops, config)
    audio_entrypoint = _emit_audio_wav_entrypoint(ops, config)
    audio_subsampling_entrypoint = _emit_audio_subsampling_entrypoint(ops, config)
    audio_relative_position_entrypoint = _emit_audio_relative_position_entrypoint(
        ops, config
    )
    audio_fastconformer_block_entrypoint = (
        _emit_audio_fastconformer_block_entrypoint(ops, config)
    )
    audio_encoder_projection_entrypoint = (
        _emit_audio_encoder_projection_entrypoint(ops, config)
    )
    audio_encoder_finalize_entrypoint = (
        _emit_audio_encoder_finalize_entrypoint(ops, config)
    )
    audio_encoder_entrypoint = _emit_audio_encoder_entrypoint(ops, config)
    audio_decoder_entrypoint = _emit_audio_decoder_entrypoint(ops, config)
    audio_tdt_entrypoint = _emit_audio_tdt_entrypoint(ops, config)
    if (
        not embedded_prefill
        and not bridge_api
        and not audio_entrypoint
        and not audio_subsampling_entrypoint
        and not audio_relative_position_entrypoint
        and not audio_fastconformer_block_entrypoint
        and not audio_encoder_projection_entrypoint
        and not audio_encoder_finalize_entrypoint
        and not audio_encoder_entrypoint
        and not audio_decoder_entrypoint
        and not audio_tdt_entrypoint
    ):
        return code

    extra_parts = []
    if embedded_prefill:
        extra_parts.append(embedded_prefill)
        if str(config.get("artifact_scope", "")).strip().lower() == "encoder_only":
            encoder_tokens = int(
                config.get(
                    "context_length",
                    config.get("audio_conv2_output_frames", 0),
                )
                or 0
            )
            if encoder_tokens <= 0:
                raise RuntimeError(
                    "encoder_only artifact requires a positive context_length execution extent"
                )
            extra_parts.append(
                f"""
CK_EXPORT int ck_model_run_encoder(void) {{
    if (!g_model) return -1;
    ck_prefill_from_embedded(g_model, {encoder_tokens});
    return 0;
}}
"""
            )
    if audio_entrypoint:
        extra_parts.append(audio_entrypoint)
    if audio_subsampling_entrypoint:
        extra_parts.append(audio_subsampling_entrypoint)
    if audio_relative_position_entrypoint:
        extra_parts.append(audio_relative_position_entrypoint)
    if audio_fastconformer_block_entrypoint:
        extra_parts.append(audio_fastconformer_block_entrypoint)
    if audio_encoder_projection_entrypoint:
        extra_parts.append(audio_encoder_projection_entrypoint)
    if audio_encoder_finalize_entrypoint:
        extra_parts.append(audio_encoder_finalize_entrypoint)
    if audio_encoder_entrypoint:
        extra_parts.append(audio_encoder_entrypoint)
    if audio_decoder_entrypoint:
        extra_parts.append(audio_decoder_entrypoint)
    if audio_tdt_entrypoint:
        extra_parts.append(audio_tdt_entrypoint)
    if bridge_api:
        extra_parts.append(bridge_api)
    return code + "\n\n" + "\n\n".join(extra_parts)


def _patch_standalone_prefill_runtime(code: str, layout_obj: Dict[str, Any]) -> str:
    if str(layout_obj.get("mode", "")).lower() != "prefill":
        return code

    code = code.replace("vocab_size * sizeof(float)", "VOCAB_SIZE * sizeof(float)")

    bad_copy_pat = re.compile(
        r"(    /\* Op \d+: memmove \(copy_last_logits\) layer=-1 section=footer \*/\n)"
        r"    memmove\(\n"
        r"        \(void\*\)\(model->bump \+ A_EMBEDDED_INPUT\),\n"
        r"        \(const void\*\)\(model->bump \+ A_LAYER_INPUT\),\n"
        r"        VOCAB_SIZE \* sizeof\(float\)\n"
        r"    \);\n"
    )
    code = bad_copy_pat.sub(
        r"\1"
        "    /* v8 standalone prefill compat: skip invalid generic copy_last_logits.\n"
        "     * The real prefill bridge emits a correct logits fixup later in the file. */\n"
        "    (void)0;\n",
        code,
        count=1,
    )

    return code


def _inject_decode_attention_parity_dumps(code: str, layout_obj: Dict[str, Any]) -> str:
    cfg = dict(layout_obj.get("config", {}) or {})
    if str(cfg.get("logits_layout", "")).lower() != "last":
        return code

    attn_pat = re.compile(
        r"(/\* Op \d+: attention_forward_decode_head_major_gqa_[A-Za-z0-9_]+ \(attn\) layer=(\d+) section=body \*/\n"
        r"(?:    [^\n]*\n)+?"
        r"    \);\n)"
        r"(    if \(stop_seq == \d+\) return;\n)",
        re.M,
    )

    def repl(match: re.Match[str]) -> str:
        call_block = match.group(1)
        layer = int(match.group(2))
        stop_line = match.group(3)
        dump_block = (
            "    #ifdef CK_PARITY_DUMP\n"
            f'    ck_dump_tensor((float*)(model->bump + A_ATTN_SCRATCH), {layer}, "kqv_out", NUM_HEADS * HEAD_DIM);\n'
            "    #endif\n"
        )
        return call_block + dump_block + stop_line

    return attn_pat.sub(repl, code)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="v8 codegen wrapper over the stable v7 emitter")
    ap.add_argument("--ir", type=Path, required=True, help="Call-ready IR JSON (IR Lower 3)")
    ap.add_argument("--layout", type=Path, required=True, help="Memory layout JSON")
    ap.add_argument("--output", type=Path, required=True, help="Output C file")
    ap.add_argument("--prefill", type=Path, default=None, help="Optional lowered prefill IR for decoder runtimes")
    ap.add_argument("--resident-append", action="store_true",
                    help="Emit a separate map-qualified resident suffix entry")
    ap.add_argument("--prefill-layout", type=Path, default=None, help="Optional prefill layout JSON for hybrid decode+prefill runtimes")
    ap.add_argument("--init", type=Path, default=None, help="Optional init_call.json")
    ap.add_argument("--generation-config", type=Path, default=None, help="Optional generation_config.json")
    ap.add_argument("--debug", action="store_true", help="Emit debug dumps")
    ap.add_argument("--profile", action="store_true", help="Emit profiling wrappers")
    ap.add_argument("--parity-dump", action="store_true", help="Emit parity dump helpers")
    ap.add_argument("--granular-test", action="store_true", help="Emit parity dumps and a generated-op cutpoint map for stitched parity debugging")
    ap.add_argument("--granular-report", type=Path, default=None, help="Optional JSON output for --granular-test cutpoints")
    ap.add_argument("--strict-contracts", action="store_true", help="Fail on strict contract/codegen errors")
    args = ap.parse_args(argv)
    emit_parity_dumps = bool(args.parity_dump or args.granular_test)

    with open(args.ir, "r", encoding="utf-8") as f:
        ir_obj = _patch_codegen_config(json.load(f))
    with open(args.layout, "r", encoding="utf-8") as f:
        layout_obj = _patch_codegen_config(json.load(f))
    decode_row_layout_obj = copy.deepcopy(layout_obj)
    if (ir_obj.get("config") or {}).get("runtime_extent_contract"):
        if not ir_obj.get("entry"):
            raise RuntimeError("bounded call IR is missing its circuit-declared native entry")
        if args.prefill or args.prefill_layout or args.init or args.generation_config:
            raise RuntimeError("bounded native entry does not accept decoder companion artifacts")
        code = codegen_checked_calls_v8.emit_checked_calls(
            ir_obj, Path(__file__).resolve().parents[3]
        )
        args.output.write_text(code, encoding="utf-8")
        print(f"Generated: {args.output}")
        return 0
    supplied_prefill_obj = None
    if args.prefill is not None:
        with open(args.prefill, "r", encoding="utf-8") as f:
            supplied_prefill_obj = _patch_codegen_config(json.load(f))
    uses_generated_batched_prefill = _uses_generated_batched_prefill(
        ir_obj, supplied_prefill_obj
    )
    prefill_obj = None
    prefill_layout_obj = None
    if args.prefill_layout is not None and uses_generated_batched_prefill:
        with open(args.prefill_layout, "r", encoding="utf-8") as f:
            prefill_layout_obj = _patch_codegen_config(json.load(f))
        layout_obj = _build_hybrid_decode_prefill_layout(layout_obj, prefill_layout_obj)
    if supplied_prefill_obj is not None and uses_generated_batched_prefill:
        prefill_obj = _normalize_prefill_for_decode_layout(
            supplied_prefill_obj, layout_obj
        )
    prefill_continuation_ops = (
        _prefill_phase_decode_ops(
            ir_obj.get("operations", []), prefill_obj.get("operations", []))
        if prefill_obj is not None else None
    )
    prefill_tail_ops = None
    if prefill_continuation_ops is not None:
        prefill_obj = copy.deepcopy(prefill_obj)
        prefill_obj.setdefault("config", {})[
            "prefill_continuation_entry"] = "ck_decode_prefill_continuation"
        row_group_alignment = _prefill_row_group_alignment(
            prefill_obj.get("operations", []))
        if row_group_alignment > 1:
            prefill_tail_ops = _prefill_phase_decode_ops(
                ir_obj.get("operations", []), prefill_obj.get("operations", []),
                tail_reduction=True)
            prefill_obj["config"]["prefill_initial_chunk_alignment"] = (
                row_group_alignment)
            prefill_obj["config"]["prefill_tail_continuation_entry"] = (
                "ck_decode_prefill_tail_continuation")
            # The first call's residual rows use the provider's tail reduction.
            # A later append cannot retroactively turn those rows into a full
            # group. Carry the selected provider boundary into the public
            # generated entry so external staged calls fail before mutation.
            ir_obj.setdefault("config", {})["prefill_append_row_group"] = (
                prefill_obj["config"]["prefill_initial_chunk_alignment"])
    if prefill_obj is not None:
        minimum_prefixes = [
            op.get("prefill_append_min_prefix")
            for op in prefill_obj.get("operations", [])
            if op.get("prefill_append_min_prefix") is not None
        ]
        if minimum_prefixes:
            if any(type(value) is not int or value < 1 for value in minimum_prefixes):
                raise RuntimeError("invalid selected prefill minimum prefix")
            ir_obj.setdefault("config", {})["prefill_append_min_prefix"] = max(
                minimum_prefixes)
        append_alignments = [
            op.get("prefill_append_alignment")
            for op in prefill_obj.get("operations", [])
            if op.get("prefill_append_alignment") is not None
        ]
        if append_alignments:
            if any(type(value) is not int or value < 1
                   for value in append_alignments):
                raise RuntimeError("invalid selected prefill append alignment")
            ir_obj.setdefault("config", {})["prefill_append_alignment"] = (
                math.lcm(*append_alignments))

    config = ir_obj.setdefault("config", {})
    config.pop("prefill_resident_alignment", None)
    if args.resident_append:
        phase = _resident_append_alignment((prefill_obj or {}).get("operations", []))
        if phase >= config["prefill_append_alignment"] or config["prefill_append_alignment"] % phase:
            raise RuntimeError("no finer resident append phase available")
        config["prefill_resident_alignment"] = phase

    init_call_obj = None
    init_path = args.init if args.init is not None else args.ir.parent / "init_call.json"
    if init_path.exists():
        with open(init_path, "r", encoding="utf-8") as f:
            init_call_obj = _patch_codegen_config(json.load(f))
    generation_config_obj = None
    generation_path = args.generation_config
    if generation_path is None:
        candidate = args.ir.parent / "generation_config.json"
        if candidate.exists():
            generation_path = candidate
    if generation_path is not None and generation_path.exists():
        with open(generation_path, "r", encoding="utf-8") as f:
            generation_config_obj = json.load(f)

    with tempfile.TemporaryDirectory(prefix="codegen_v8_") as td:
        td_path = Path(td)
        ir_path = td_path / "call.v8.json"
        layout_path = td_path / "layout.v8.json"
        core_ir_obj = ir_obj
        artifact_scope = str(
            (ir_obj.get("config") or {}).get("artifact_scope", "")
        ).strip().lower()
        if artifact_scope in {
            "encoder_only",
            "audio_frontend",
            "audio_subsampling",
            "audio_encoder_block",
            "audio_encoder",
            "audio_decoder",
            "audio_transducer",
            "audio_transcription",
        }:
            core_ir_obj = dict(ir_obj)
            core_ir_obj["operations"] = [
                op
                for op in ir_obj.get("operations", [])
                if str(op.get("op", ""))
                not in (
                    _AUDIO_FRONTEND_OPS
                    | _AUDIO_SUBSAMPLING_OPS
                    | _AUDIO_FASTCONFORMER_BLOCK_OPS
                    | _AUDIO_ENCODER_PROJECTION_OPS
                    | _AUDIO_ENCODER_FINALIZE_OPS
                    | _AUDIO_DECODER_BLOCK_OPS
                    | _AUDIO_DECODER_FINALIZE_OPS
                    | _AUDIO_TDT_OPS
                )
            ]
        requires_embedded_entry = (
            (prefill_obj is not None and args.prefill_layout is None)
            or (supplied_prefill_obj is not None and not uses_generated_batched_prefill
                and "multimodal_bridge_contract" in (ir_obj.get("config") or {})))
        entry_config = dict(ir_obj.get("config") or {})
        entry_config.update(layout_obj.get("config") or {})
        prepared_embedding = entry_config.get("prepared_embedding_decode", False)
        if type(prepared_embedding) is not bool:
            raise ValueError("prepared_embedding_decode must be a boolean")
        last_logits = str(entry_config.get("logits_layout", "")).lower() == "last"
        if prepared_embedding and not last_logits:
            raise ValueError("prepared embedding decode requires last-token logits")
        if (requires_embedded_entry or prepared_embedding) and last_logits:
            from embedded_entry_contract_v8 import plan_embedded_decode_entry
            core_ir_obj = dict(core_ir_obj)
            core_ir_obj["embedded_decode_entry"] = plan_embedded_decode_entry(
                core_ir_obj.get("operations", []), entry_config)
        ir_path.write_text(json.dumps(core_ir_obj, indent=2), encoding="utf-8")
        layout_path.write_text(json.dumps(layout_obj, indent=2), encoding="utf-8")
        prefill_code = ""
        if prefill_obj is not None:
            from sequence_state_contract_v8 import resolve_sequence_state_contract
            sequence_config = dict(ir_obj.get("config", {}) or {})
            sequence_config.update(layout_obj.get("config", {}) or {})
            decode_state = resolve_sequence_state_contract(
                layout_obj, sequence_config, ir_obj.get("operations", []))
            if (decode_state and "recurrent_conv_state_bytes" in decode_state and
                    resolve_sequence_state_contract(
                        layout_obj, sequence_config,
                        prefill_obj.get("operations", [])) is None):
                raise RuntimeError(
                    "generated recurrent prefill does not preserve the sequence-state operand contract"
                )
            prefill_path = td_path / "prefill.v8.json"
            prefill_path.write_text(json.dumps(prefill_obj, indent=2), encoding="utf-8")
            prefill_code = codegen_prefill_v8.generate_prefill(
                prefill_path,
                profile=args.profile,
                dump=emit_parity_dumps,
            )
        code = codegen_core_v8.generate(
            ir_path,
            layout_path,
            debug=args.debug,
            init_call=init_call_obj,
            profile=args.profile,
            dump=emit_parity_dumps,
            strict_contracts=args.strict_contracts,
            batch_row_layout=decode_row_layout_obj,
            prefill_continuation_ops=prefill_continuation_ops,
            prefill_tail_ops=prefill_tail_ops if prefill_obj is not None and
                prefill_obj["config"].get("prefill_tail_continuation_entry") else None,
        )
        sequential_mixed_bridge_emitted = False
        if prefill_code:
            insert_marker = "#include <math.h>"
            if insert_marker in code:
                code = code.replace(
                    insert_marker,
                    insert_marker + "\n\n/* Prefill support enabled */\n#define CK_HAS_PREFILL 1",
                    1,
                )
            code = code + "\n\n" + prefill_code
            from sequence_state_contract_v8 import supports_kv_prefix_rewind
            from sequence_state_codegen_v8 import emit_kv_prefix_rewind
            if supports_kv_prefix_rewind(layout_obj, ir_obj, prefill_obj):
                code += emit_kv_prefix_rewind()
            if args.prefill_layout is None:
                code = _inject_decode_runtime_multimodal_fallback(code, layout_obj, ir_obj)
        elif (
            supplied_prefill_obj is not None
            and not uses_generated_batched_prefill
            and "multimodal_bridge_contract" in (ir_obj.get("config") or {})
        ):
            contract = (ir_obj.get("config") or {}).get("multimodal_bridge_contract")
            if not isinstance(contract, dict) or not contract:
                raise RuntimeError("sequential multimodal decode has an invalid bridge contract")
            bridge_api = codegen_prefill_v8.emit_multimodal_bridge_api(
                ir_obj.get("operations") or [], ir_obj.get("config") or {}
            )
            if not bridge_api:
                raise RuntimeError("sequential multimodal decode has no resolved bridge API")
            code = _inject_decode_runtime_multimodal_fallback(
                code + "\n\n" + bridge_api, layout_obj, ir_obj
            )
            sequential_mixed_bridge_emitted = True
        elif str(layout_obj.get("mode", "")).lower() == "prefill":
            code = _inject_prefill_multimodal_bridge(
                code,
                ir_obj,
                profile=args.profile,
                dump=emit_parity_dumps,
            )
        elif artifact_scope in {
            "audio_frontend",
            "audio_subsampling",
            "audio_encoder_block",
            "audio_encoder",
            "audio_decoder",
            "audio_transducer",
            "audio_transcription",
        }:
            # Component artifacts use dedicated native entry points even when
            # their primary layout is decode-shaped for the shared emitter.
            code = _inject_prefill_multimodal_bridge(
                code,
                ir_obj,
                profile=args.profile,
                dump=emit_parity_dumps,
            )
        if emit_parity_dumps:
            code = _inject_decode_attention_parity_dumps(code, layout_obj)
        code = _inject_vision_only_fallbacks(code, layout_obj)
        code = _patch_standalone_prefill_runtime(code, layout_obj)
        code = _inject_missing_rope_init(code, layout_obj, init_call_obj)
        code = _inject_strict_vision_encoder_oracle(code, layout_obj)
        from sequence_state_contract_v8 import resolve_sequence_state_contract

        sequence_config = dict(ir_obj.get("config", {}) or {})
        sequence_config.update(layout_obj.get("config", {}) or {})
        sequence_contract = resolve_sequence_state_contract(
            layout_obj, sequence_config, ir_obj.get("operations", ir_obj.get("ops", [])))
        code = _inject_activation_lookup_api(
            code, layout_obj, sequence_switch=bool(sequence_contract),
            sequence_recurrent=bool(sequence_contract and
                                    "recurrent_conv_state_bytes" in sequence_contract),
        )
        include_marker = "#include <math.h>"
        abi_include = '#include "ck_model_abi_v8.h"'
        if abi_include not in code:
            if include_marker in code:
                code = code.replace(include_marker, include_marker + "\n" + abi_include, 1)
            else:
                code = abi_include + "\n" + code
        code += "\n\n" + _emit_runtime_capability_api(
            ir_obj,
            layout_obj,
            init_call_obj,
            generation_config_obj,
            has_mixed_prefill=bool(prefill_code) or sequential_mixed_bridge_emitted or
            str(layout_obj.get("mode", "")).lower() == "prefill",
            row_layout_obj=decode_row_layout_obj,
        )
        generation_policy_api = ""
        if str((ir_obj.get("config") or {}).get("artifact_scope") or "").lower() != "encoder_only":
            generation_policy_api = _emit_generation_policy_api(generation_config_obj)
        if generation_policy_api:
            code += "\n\n" + generation_policy_api

    if "CK_EXPORT int ck_model_forward_segments_grid_ex(" in code:
        code += _emit_visual_prefix_contract(sequence_config)
    if "CK_EXPORT int ck_model_decode_batch2(" in code:
        # The compiled batch entry attests the exact generated source prefix.
        # The appended identity function is excluded to avoid a self-hash.
        import hashlib
        source_digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        code += ("\n\nCK_EXPORT const char *ck_model_generated_source_sha256(void) {\n"
                 f'    return "{source_digest}";\n' + "}\n")
    args.output.write_text(code, encoding="utf-8")
    if core_ir_obj.get("embedded_decode_entry") is not None:
        import hashlib
        args.output.with_suffix(".entries.json").write_text(json.dumps(dict(
            schema="cke.generated-entry-contracts.v1",
            generated_c_sha256=hashlib.sha256(code.encode("utf-8")).hexdigest(),
            embedded_decode_entry=core_ir_obj["embedded_decode_entry"],
        ), indent=2) + "\n", encoding="utf-8")
    if args.granular_report is not None:
        args.granular_report.parent.mkdir(parents=True, exist_ok=True)
        args.granular_report.write_text(
            json.dumps(_granular_cutpoint_report(ir_obj, layout_obj), indent=2),
            encoding="utf-8",
        )
    print(f"Generated: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
