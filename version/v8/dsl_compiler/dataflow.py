"""Logical operation dataflow and slot definitions."""




# ═══════════════════════════════════════════════════════════════════════════════
# DATAFLOW DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════════
# Each op type defines:
#   - inputs: {input_name: slot_name} - which logical slot this input reads from
#   - outputs: {output_name: slot_name} - which logical slot this output writes to
#   - dtype: output dtype (fp32, q8_0, q8_k, etc.)
#
# Slot names are logical (not physical buffers):
#   - "main_stream"     : Primary activation stream (fp32)
#   - "main_stream_q8"  : Quantized activation stream (q8_0 or q8_k)
#   - "residual"        : Saved residual for skip connection
#   - "q_scratch"       : Q projection output
#   - "k_scratch"       : K projection output
#   - "v_scratch"       : V projection output
#   - "recurrent_*"     : Recurrent packed/split intermediate slots
#   - "attn_scratch"    : Attention output
#   - "mlp_scratch"     : MLP gate_up output
#   - "branch_stream"   : Branch-local merged token stream (fp32)
#   - "branch_normed"   : Branch-local normalized stream (fp32)
#   - "branch_mlp"      : Branch-local MLP scratch (fp32)
#   - "branch_collect"  : Collected branch outputs awaiting stitch
#   - "vision_output"   : Final stitched vision embedding output
#   - "vision_positions": Vision-side position IDs / route metadata (i32)
#   - "kv_cache"        : KV cache (persistent across tokens)
#   - "external:X"      : External input (token_ids, etc.)
# ═══════════════════════════════════════════════════════════════════════════════

OP_DATAFLOW = {
    "layernorm_rows_param_checked": {
        "inputs": {"input": "external:features"},
        "outputs": {"output": {"slot": "normalized_features", "dtype": "fp32"}},
    },
    "audio_conv1d_checked": {
        "inputs": {"input": "external:audio_features"},
        "outputs": {"output": {"slot": "audio_conv_output", "dtype": "fp32"}},
    },
    "audio_conv1d_depthwise_checked": {
        "inputs": {"input": "external:audio_features"},
        "outputs": {"output": {"slot": "audio_conv_output", "dtype": "fp32"}},
    },
    "audio_conv1d_dilated_checked": {
        "inputs": {"input": "external:audio_features"},
        "outputs": {"output": {"slot": "audio_conv_output", "dtype": "fp32"}},
    },
    "sinusoidal_features_checked": {
        "inputs": {"positions": "external:positions"},
        "outputs": {"output": {"slot": "features", "dtype": "fp32"}},
    },
    "sinusoidal_constant_tables_checked": {
        "inputs": {},
        "outputs": {"sine": {"slot": "sine", "dtype": "fp32"}, "cosine": {"slot": "cosine", "dtype": "fp32"}},
    },
    "rope_pairwise_rows_checked": {
        "inputs": {"input": "external:input", "cosine": "external:cosine", "sine": "external:sine"},
        "outputs": {"output": {"slot": "rotated", "dtype": "fp32"}},
    },
    "audio_noise_counter_gaussian": {"inputs": {}, "outputs": {"output": {"slot": "noise", "dtype": "fp32"}}},
    "audio_spectrum_cartesian_checked": {"inputs": {"input": "external:input"}, "outputs": {"real": {"slot": "real", "dtype": "fp32"}, "imag": {"slot": "imag", "dtype": "fp32"}}},
    "audio_istft_complex_window_checked": {
        "inputs": {"real": "external:real", "imag": "external:imag", "window": "external:window"},
        "outputs": {"output": {"slot": "waveform", "dtype": "fp32"}},
    },
    "audio_upsample_linear_checked": {
        "inputs": {"input": "external:audio_features"},
        "outputs": {"output": {"slot": "upsampled_features", "dtype": "fp32"}},
    },
    "audio_upsample_nearest_checked": {
        "inputs": {"input": "external:audio_features"},
        "outputs": {"output": {"slot": "upsampled_features", "dtype": "fp32"}},
    },
    "audio_conv_transpose1d_depthwise_checked": {
        "inputs": {"input": "external:audio_features"},
        "outputs": {"output": {"slot": "transposed_convolution_output", "dtype": "fp32"}},
    },
    "audio_conv_transpose1d_dense_checked": {
        "inputs": {"input": "external:audio_features"},
        "outputs": {"output": {"slot": "transposed_convolution_output", "dtype": "fp32"}},
    },
    "audio_conv_transpose1d_dense_crop_right_checked": {
        "inputs": {"input": "external:audio_features"},
        "outputs": {"output": {"slot": "cropped_transposed_convolution_output", "dtype": "fp32"}},
    },
    "audio_reflect_pad1d_left_checked": {
        "inputs": {"input": "external:audio_features"},
        "outputs": {"output": {"slot": "reflected_features", "dtype": "fp32"}},
    },
    "audio_zero_pad1d_left_checked": {
        "inputs": {"input": "external:audio_features"},
        "outputs": {"output": {"slot": "zero_padded_features", "dtype": "fp32"}},
    },
    "transpose_strided_checked": {
        "inputs": {"input": "external:features"},
        "outputs": {"output": {"slot": "transposed_features", "dtype": "fp32"}},
    },
    "leaky_relu_strided_checked": {
        "inputs": {"input": "external:features"},
        "outputs": {"output": {"slot": "activated_features", "dtype": "fp32"}},
    },
    "silu_strided_checked": {
        "inputs": {"input": "external:features"},
        "outputs": {"output": {"slot": "activated_features", "dtype": "fp32"}},
    },
    "rmsnorm_rows_checked": {
        "inputs": {"input": "external:features"},
        "outputs": {"output": {"slot": "normalized_features", "dtype": "fp32"}},
    },
    "linear_rows_checked_no_bias": {
        "inputs": {"input": "external:features"},
        "outputs": {"output": {"slot": "projected_features", "dtype": "fp32"}},
    },
    "token_head_layout_checked": {
        "inputs": {"input": "external:features"},
        "outputs": {"output": {"slot": "converted_features", "dtype": "fp32"}},
    },
    "add_rows_checked": {
        "inputs": {"left": "external:left", "right": "external:right"},
        "outputs": {"output": {"slot": "summed_features", "dtype": "fp32"}},
    },
    "indexed_sum_rows_checked": {
        "inputs": {"left": "external:left", "right": "external:right",
                   "left_indices": "external:left_indices",
                   "right_indices": "external:right_indices"},
        "outputs": {"output": {"slot": "summed_rows", "dtype": "fp32"}},
    },
    "silu_mul_rows_checked": {
        "inputs": {"gate": "external:gate", "up": "external:up"},
        "outputs": {"output": {"slot": "activated_features", "dtype": "fp32"}},
    },
    "softcapped_swiglu_rows_checked": {
        "inputs": {"gate": "external:gate", "up": "external:up"},
        "outputs": {"output": {"slot": "activated_features", "dtype": "fp32"}},
    },
    "rope_qk_bounded": {
        "inputs": {"q": "external:q", "k": "external:k"},
        "outputs": {"q": {"slot": "rotated_q", "dtype": "fp32"},
                    "k": {"slot": "rotated_k", "dtype": "fp32"}},
    },
    "attention_causal_bounded": {
        "inputs": {"q": "external:q", "k": "external:k", "v": "external:v"},
        "outputs": {"out": {"slot": "attention_output", "dtype": "fp32"}},
    },
    "rmsnorm_f32_square_f64_sum_rows_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "normalized", "dtype": "fp32"}},
    },
    "embedding_lookup_q8_0_checked": {
        "inputs": {"ids": "external:token_ids"},
        "outputs": {"output": {"slot": "embedding", "dtype": "fp32"}},
    },
    "embedding_lookup_q4_k_checked": {
        "inputs": {"ids": "external:token_ids"},
        "outputs": {"output": {"slot": "embedding", "dtype": "fp32"}},
    },
    "embedding_lookup_q5_k_checked": {
        "inputs": {"ids": "external:token_ids"},
        "outputs": {"output": {"slot": "embedding", "dtype": "fp32"}},
    },
    "copy_last_row_checked": {
        "inputs": {"input": "input"},
        "outputs": {"output": {"slot": "last_row", "dtype": "fp32"}},
    },
    "softcap_logits_checked": {
        "inputs": {"input": "logits"},
        "outputs": {"output": {"slot": "capped_logits", "dtype": "fp32"}},
    },
    "log_position_scale_rows_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "scaled", "dtype": "fp32"}},
    },
    "causal_dynamic_depthwise_residual_checked": {
        "inputs": {"input": "external:input", "dynamic": "external:dynamic", "history": "external:history"},
        "outputs": {"output": {"slot": "convolved", "dtype": "fp32"},
                    "history": {"slot": "history", "dtype": "fp32"}},
    },
    "causal_depthwise_residual_checked": {
        "inputs": {"input": "external:input", "history": "external:history"},
        "outputs": {"output": {"slot": "convolved", "dtype": "fp32"},
                    "history": {"slot": "history", "dtype": "fp32"}},
    },
    "kv_cache_l2_rms_append_checked": {
        "inputs": {"k": "external:k", "v": "external:v",
                   "cache_k": "external:cache_k", "cache_v": "external:cache_v"},
        "outputs": {"cache_k": {"slot": "cache_k", "dtype": "fp32"},
                    "cache_v": {"slot": "cache_v", "dtype": "fp32"}},
    },
    "gqa_relative_sink_checked": {
        "inputs": {"query": "external:query", "key": "external:key", "value": "external:value",
                   "relative": "external:relative", "sink": "external:sink"},
        "outputs": {"output": {"slot": "attention_output", "dtype": "fp32"}},
    },
    "kv_cache_seed_checked": {
        "inputs": {"k": "external:k", "v": "external:v",
                   "cache_k": "external:cache_k", "cache_v": "external:cache_v"},
        "outputs": {"cache_k": {"slot": "cache_k", "dtype": "fp32"},
                    "cache_v": {"slot": "cache_v", "dtype": "fp32"}},
    },
    "attention_decode_append_checked": {
        "inputs": {"q": "external:q", "k_new": "external:k_new",
                   "v_new": "external:v_new", "cache_k": "external:cache_k",
                   "cache_v": "external:cache_v"},
        "outputs": {"out": {"slot": "attention_output", "dtype": "fp32"},
                    "cache_k": {"slot": "cache_k", "dtype": "fp32"},
                    "cache_v": {"slot": "cache_v", "dtype": "fp32"}},
    },
    "attention_sliding_bounded": {
        "inputs": {"q": "external:q", "k": "external:k", "v": "external:v"},
        "outputs": {"out": {"slot": "attention_output", "dtype": "fp32"}},
    },
    "channel_scale_rows_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "channel_scaled_output", "dtype": "fp32"}},
    },
    "feature_concat_broadcast_rows": {
        "inputs": {"input": "external:features", "feature": "external:feature"},
        "outputs": {"output": {"slot": "broadcast_concat", "dtype": "fp32"}},
    },
    "audio_lstm_bidirectional_scan": {
        "inputs": {"input": "external:sequence"},
        "outputs": {"output": {"slot": "scan_output", "dtype": "fp32"}},
    },
    "audio_adaptive_layer_norm": {
        "inputs": {"input": "external:sequence", "style": "external:style"},
        "outputs": {"output": {"slot": "adaptive_norm_output", "dtype": "fp32"}},
    },
    "audio_adain_instance_norm": {
        "inputs": {"input": "external:features", "style_affine": "external:style_affine"},
        "outputs": {"output": {"slot": "adaptive_instance_norm_output", "dtype": "fp32"}},
    },
    "audio_scaled_residual_add": {
        "inputs": {"residual": "external:residual", "branch": "external:branch"},
        "outputs": {"output": {"slot": "residual_sum", "dtype": "fp32"}},
    },
    "audio_scaled_sum_strided_checked": {
        "inputs": {"left": "external:left", "right": "external:right"},
        "outputs": {"output": {"slot": "scaled_sum", "dtype": "fp32"}},
    },
    "audio_concat_channels_checked": {
        "inputs": {"left": "external:left", "right": "external:right"},
        "outputs": {"output": {"slot": "channel_concat", "dtype": "fp32"}},
    },
    "attention_full_token_major_checked": {
        "inputs": {"query": "external:query", "key": "external:key", "value": "external:value"},
        "outputs": {"output": {"slot": "attention_context", "dtype": "fp32"}},
    },
    "linear_rows_checked": {
        "inputs": {"input": "external:linear_input"},
        "outputs": {"output": {"slot": "linear_output", "dtype": "fp32"}},
    },
    "clip_strided_checked": {
        "inputs": {"input": "external:clip_input"},
        "outputs": {"output": {"slot": "clip_output", "dtype": "fp32"}},
    },
    "tanh_strided_checked": {
        "inputs": {"input": "external:tanh_input"},
        "outputs": {"output": {"slot": "tanh_output", "dtype": "fp32"}},
    },
    "audio_snake_strided_checked": {
        "inputs": {"input": "external:snake_input"},
        "outputs": {"output": {"slot": "snake_output", "dtype": "fp32"}},
    },
    "audio_snake_beta_strided_checked": {
        "inputs": {"input": "external:snake_beta_input"},
        "outputs": {"output": {"slot": "snake_beta_output", "dtype": "fp32"}},
    },
    "embedding_three_table_layer_norm": {
        "inputs": {"word_ids": "external:word_ids", "type_ids": "external:type_ids"},
        "outputs": {"output": {"slot": "embedding_output", "dtype": "fp32"}},
    },
    "embedding_lookup_checked": {
        "inputs": {"ids": "external:ids"},
        "outputs": {"output": {"slot": "embedding_output", "dtype": "fp32"}},
    },
    "embedding_lookup_token_major_checked": {
        "inputs": {"ids": "external:ids"},
        "outputs": {"output": {"slot": "embedding_output", "dtype": "fp32"}},
    },
    "argmax_last_row_checked": {
        "inputs": {"values": "external:values"},
        "outputs": {"index": {"slot": "selected_index", "dtype": "i32"}},
    },
    "select_next_id_checked": {
        "inputs": {"values": "external:values"},
        "outputs": {"index": {"slot": "selected_index", "dtype": "i32"}},
    },
    "repetition_penalty_last_row_checked": {
        "inputs": {"values": "external:values", "history": "external:history"},
        "outputs": {"output": {"slot": "adjusted_logits", "dtype": "fp32"}},
    },
    "calibrated_prefix_softmax_rows_checked": {
        "inputs": {"logits": "external:logits", "counts": "external:counts", "temperatures": "external:temperatures"},
        "outputs": {"output": {"slot": "calibrated_probabilities", "dtype": "fp32"}},
    },
    "prefix_softmax_rows_checked": {
        "inputs": {"logits": "external:logits", "counts": "external:counts"},
        "outputs": {"output": {"slot": "prefix_probabilities", "dtype": "fp32"}},
    },
    "concat_i32_checked": {
        "inputs": {"left": "external:left", "right": "external:right"},
        "outputs": {"output": {"slot": "concatenated_ids", "dtype": "i32"}},
    },
    "copy_i32_span_checked": {
        "inputs": {"source": "external:source"},
        "outputs": {"destination": {"slot": "copied_ids", "dtype": "i32"}},
    },
    "broadcast_add_rows_checked": {
        "inputs": {"left": "external:left", "right": "external:right"},
        "outputs": {"output": {"slot": "broadcast_add_rows_checked_output", "dtype": "fp32"}},
    },
    "indexed_pair_features_checked": {
        "inputs": {"left": "external:left", "right": "external:right", "indices": "external:indices"},
        "outputs": {"output": {"slot": "indexed_pair_features_checked_output", "dtype": "fp32"}},
    },
    "indexed_cosine_rows_checked": {
        "inputs": {"left": "external:left", "right": "external:right", "indices": "external:indices"},
        "outputs": {"output": {"slot": "indexed_cosine_rows_checked_output", "dtype": "fp32"}},
    },
    "scalar_exp_clamped_checked": {
        "inputs": {},
        "outputs": {"output": {"slot": "scalar_exp_clamped_checked_output", "dtype": "fp32"}},
    },
    "scalar_sigmoid_checked": {
        "inputs": {},
        "outputs": {"output": {"slot": "scalar_sigmoid_checked_output", "dtype": "fp32"}},
    },
    "scale_vector_checked": {
        "inputs": {"input": "external:input", "gain": "external:gain"},
        "outputs": {"output": {"slot": "scale_vector_checked_output", "dtype": "fp32"}},
    },
    "indexed_pair_features_backward_checked": {
        "inputs": {"left": "external:left", "right": "external:right", "indices": "external:indices", "d_output": "external:d_output"},
        "outputs": {"d_left": {"slot": "indexed_pair_features_backward_d_left", "dtype": "fp32"}, "d_right": {"slot": "indexed_pair_features_backward_d_right", "dtype": "fp32"}},
    },
    "indexed_normalized_dot_backward_checked": {
        "inputs": {"left": "external:left", "right": "external:right", "indices": "external:indices", "d_output": "external:d_output"},
        "outputs": {"d_left": {"slot": "indexed_normalized_dot_backward_d_left", "dtype": "fp32"}, "d_right": {"slot": "indexed_normalized_dot_backward_d_right", "dtype": "fp32"}},
    },
    "indexed_cosine_rows_backward_checked": {
        "inputs": {"left": "external:left", "right": "external:right", "indices": "external:indices", "d_output": "external:d_output"},
        "outputs": {"d_left": {"slot": "indexed_cosine_rows_backward_d_left", "dtype": "fp32"}, "d_right": {"slot": "indexed_cosine_rows_backward_d_right", "dtype": "fp32"}},
    },
    "token_span_mean_backward_checked": {
        "inputs": {"d_output": "external:d_output", "spans": "external:spans"},
        "outputs": {"d_input": {"slot": "token_span_mean_backward_d_input", "dtype": "fp32"}},
    },
    "gelu_erf_backward_checked": {
        "inputs": {"input": "external:input", "d_output": "external:d_output"},
        "outputs": {"d_input": {"slot": "gelu_erf_backward_d_input", "dtype": "fp32"}},
    },
    "grouped_weighted_rows_backward_checked": {
        "inputs": {"options": "external:options", "fields": "external:fields",
                   "group_counts": "external:group_counts", "d_output": "external:d_output"},
        "outputs": {
            "d_options": {"slot": "grouped_weighted_rows_backward_d_options", "dtype": "fp32"},
            "d_fields": {"slot": "grouped_weighted_rows_backward_d_fields", "dtype": "fp32"},
        },
    },
    "grouped_softmax_weighted_rows_checked": {
        "inputs": {"options": "external:options", "fields": "external:fields",
                   "group_counts": "external:group_counts"},
        "outputs": {"output": {"slot": "weighted_group_rows", "dtype": "fp32"}},
    },
    "token_span_mean_checked": {
        "inputs": {"input": "external:input", "spans": "external:spans"},
        "outputs": {"output": {"slot": "pooled_rows", "dtype": "fp32"}},
    },
    "decoder_features_sequence": {
        "inputs": {"ids": "external:ids"},
        "outputs": {"output": {"slot": "decoder_features", "dtype": "fp32"}},
    },
    "last_valid_row_checked": {
        "inputs": {"input": "external:input", "span": "external:span"},
        "outputs": {"output": {"slot": "final_valid_row", "dtype": "fp32"}},
    },
    "expand_group_row_indices_checked": {
        "inputs": {"group_counts": "external:group_counts"},
        "outputs": {
            "row_indices": {"slot": "group_row_indices", "dtype": "i32"},
            "owner_indices": {"slot": "group_owner_indices", "dtype": "i32"},
        },
    },
    "attention_cross_token_major_checked": {
        "inputs": {"query": "external:query", "key": "external:key",
                   "value": "external:value"},
        "outputs": {"output": {"slot": "cross_attention_output", "dtype": "fp32"}},
    },
    "equal_i32_scalar_checked": {
        "inputs": {"requested": "external:requested",
                   "expected": "external:expected"},
        "outputs": {"checked": {"slot": "checked_scalar", "dtype": "i32"}},
    },
    "audio_duration_logits_to_frames": {
        "inputs": {"logits": "external:audio_duration_logits"},
        "outputs": {
            "durations": {"slot": "runtime_values", "dtype": "i32"},
            "expanded_frames": {"slot": "runtime_valid_extent", "dtype": "i32"},
        },
    },
    "runtime_extent_sum": {
        "inputs": {"values": "external:runtime_values"},
        "outputs": {"valid_extent": {"slot": "runtime_valid_extent", "dtype": "i32"}},
    },
    "runtime_extent_scale": {
        "inputs": {},
        "outputs": {"valid_extent": {"slot": "runtime_valid_extent", "dtype": "i32"}},
    },
    "runtime_extent_affine": {
        "inputs": {},
        "outputs": {"valid_extent": {"slot": "runtime_valid_extent", "dtype": "i32"}},
    },
    "audio_duration_expand": {
        "inputs": {"features": "external:audio_features", "durations": "external:runtime_values"},
        "outputs": {"output": {"slot": "audio_expanded", "dtype": "fp32"}},
    },
    "runtime_copy_valid": {
        "inputs": {"input": "audio_expanded"},
        "outputs": {"output": {"slot": "runtime_valid_copy", "dtype": "fp32"}},
    },
    "audio_istft_mag_phase": {
        "inputs": {"magnitude": "external:audio_magnitude", "phase": "external:audio_phase"},
        "outputs": {"output": {"slot": "audio_waveform", "dtype": "fp32"}},
    },
    "audio_spectral_head_mag_phase": {
        "inputs": {"input": "external:audio_spectral_channels"},
        "outputs": {
            "magnitude": {"slot": "audio_magnitude", "dtype": "fp32"},
            "phase": {"slot": "audio_phase", "dtype": "fp32"},
        },
    },
    "audio_harmonic_source_checked": {
        "inputs": {"f0": "external:audio_f0", "gaussian": "external:audio_gaussian"},
        "outputs": {"output": {"slot": "audio_harmonics", "dtype": "fp32"}},
    },
    "alignment_attention_dtw": {
        "inputs": {"attention": "external:attention"},
        "outputs": {"token_frames": {"slot": "token_frames", "dtype": "i32"}},
    },
    "attention_last_query_prob_trace": {
        "inputs": {"query": "cross_q_scratch", "key": "cross_k_cache"},
        "outputs": {"trace": {"slot": "attention_trace", "dtype": "fp32"}},
    },
    "audio_stft_mag_phase_checked": {
        "inputs": {"samples": "external:audio_samples", "window": "external:audio_window",
                   "cos_table": "external:audio_cos_table", "sin_table": "external:audio_sin_table"},
        "outputs": {"output": {"slot": "audio_magnitude_phase", "dtype": "fp32"}},
    },
    # Header ops
    "audio_wav_decode": {
        "inputs": {"wav_bytes": "external:audio_wav_bytes"},
        "outputs": {"mono": {"slot": "audio_samples", "dtype": "fp32"}},
    },
    "audio_pcm_decode": {
        "inputs": {"interleaved": "external:audio_pcm"},
        "outputs": {"mono": {"slot": "audio_samples", "dtype": "fp32"}},
    },
    "audio_resample": {
        "inputs": {"input": "audio_samples"},
        "outputs": {"output": {"slot": "audio_resampled", "dtype": "fp32"}},
    },
    "audio_pad_or_truncate": {
        "inputs": {"input": "audio_resampled"},
        "outputs": {"output": {"slot": "audio_normalized", "dtype": "fp32"}},
    },
    "audio_hann_window": {
        "inputs": {},
        "outputs": {"window": {"slot": "audio_window", "dtype": "fp32"}},
    },
    "audio_torch_cpu_randn": {
        "inputs": {},
        "outputs": {"output": {"slot": "audio_dither_noise", "dtype": "fp32"}},
    },
    "audio_dither": {
        "inputs": {"input": "audio_samples", "noise": "audio_dither_noise"},
        "outputs": {"output": {"slot": "audio_dithered", "dtype": "fp32"}},
    },
    "audio_preemphasis": {
        "inputs": {"input": "audio_samples"},
        "outputs": {"output": {"slot": "audio_preemphasized", "dtype": "fp32"}},
    },
    "audio_stft_tables": {
        "inputs": {},
        "outputs": {
            "window": {"slot": "audio_window", "dtype": "fp32"},
            "cos_table": {"slot": "audio_cos_table", "dtype": "fp32"},
            "sin_table": {"slot": "audio_sin_table", "dtype": "fp32"},
        },
    },
    "audio_stft": {
        "inputs": {
            "samples": "audio_normalized",
            "window": "audio_window",
            "cos_table": "audio_cos_table",
            "sin_table": "audio_sin_table",
        },
        "outputs": {"power": {"slot": "audio_power", "dtype": "fp32"}},
    },
    "audio_mel_filters": {
        "inputs": {},
        "outputs": {
            "mel_filters": {"slot": "audio_mel_filters", "dtype": "fp32"}
        },
    },
    "audio_log_mel": {
        "inputs": {
            "power": "audio_power",
            "mel_filters": "audio_mel_filters",
        },
        "outputs": {"log_mel": {"slot": "audio_features", "dtype": "fp32"}},
    },
    "audio_feature_normalize": {
        "inputs": {"input": "audio_features"},
        "outputs": {"output": {"slot": "audio_features_normalized", "dtype": "fp32"}},
    },
    "audio_fastconformer_subsampling": {
        "inputs": {"features": "audio_features_normalized"},
        "outputs": {"output": {"slot": "audio_encoder_tokens", "dtype": "fp32"}},
    },
    "audio_relative_position": {
        "inputs": {},
        "outputs": {
            "output": {"slot": "audio_relative_positions", "dtype": "fp32"}
        },
    },
    "audio_fastconformer_block": {
        "inputs": {
            "input": "audio_encoder_tokens",
            "relative_positions": "audio_relative_positions",
        },
        "outputs": {
            "output": {"slot": "audio_encoder_tokens", "dtype": "fp32"}
        },
    },
    "audio_encoder_projection": {
        "inputs": {"input": "audio_encoder_tokens"},
        "outputs": {
            "output": {"slot": "audio_encoder_projected", "dtype": "fp32"}
        },
    },
    "audio_tdt_embedding": {
        "inputs": {"tokens": "external:audio_tdt_token"},
        "outputs": {"output": {"slot": "audio_tdt_embedding", "dtype": "fp32"}},
    },
    "audio_tdt_lstm": {
        "inputs": {
            "input": "audio_tdt_embedding",
            "hidden_state_in": "external:audio_tdt_hidden_state",
            "cell_state_in": "external:audio_tdt_cell_state",
        },
        "outputs": {
            "output": {"slot": "audio_tdt_lstm_0", "dtype": "fp32"},
            "hidden_state": {"slot": "external:audio_tdt_hidden_state", "dtype": "fp32"},
            "cell_state": {"slot": "external:audio_tdt_cell_state", "dtype": "fp32"},
        },
    },
    "audio_tdt_projection": {
        "inputs": {"input": "audio_tdt_lstm_1"},
        "outputs": {"output": {"slot": "audio_tdt_decoder_projected", "dtype": "fp32"}},
    },
    "audio_tdt_joint_add": {
        "inputs": {
            "residual": "external:audio_tdt_encoder_row",
            "branch": "audio_tdt_decoder_projected",
        },
        "outputs": {"output": {"slot": "audio_tdt_joint_hidden", "dtype": "fp32"}},
    },
    "audio_relu": {
        "inputs": {"input": "mlp_scratch"},
        "outputs": {"output": {"slot": "mlp_scratch", "dtype": "fp32"}},
    },
    "audio_tdt_relu": {
        "inputs": {"input": "audio_tdt_joint_hidden"},
        "outputs": {"output": {"slot": "audio_tdt_joint_hidden", "dtype": "fp32"}},
    },
    "audio_tdt_joint_head": {
        "inputs": {"input": "audio_tdt_joint_hidden"},
        "outputs": {"output": {"slot": "audio_tdt_logits", "dtype": "fp32"}},
    },
    "audio_tdt_argmax": {
        "inputs": {"values": "audio_tdt_logits"},
        "outputs": {"index": {"slot": "audio_tdt_token_index", "dtype": "i32"}},
    },
    "audio_feature_window": {
        "inputs": {
            "wav_bytes": "external:audio_wav_bytes",
            "window": "audio_window",
            "cos_table": "audio_cos_table",
            "sin_table": "audio_sin_table",
            "mel_filters": "audio_mel_filters",
        },
        "outputs": {"log_mel": {"slot": "audio_features", "dtype": "fp32"}},
    },
    "audio_conv1d_stem_1": {
        "inputs": {"input": "audio_features"},
        "outputs": {"output": {"slot": "audio_conv_1", "dtype": "fp32"}},
    },
    "audio_conv1d_stem_2": {
        "inputs": {"input": "audio_conv_1"},
        "outputs": {"output": {"slot": "audio_conv_2", "dtype": "fp32"}},
    },
    "layout_channel_to_token": {
        "inputs": {"input": "audio_conv_2"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "cross_attn": {
        "inputs": {
            "query": "cross_q_scratch",
            "key": "cross_k_cache",
            "value": "cross_v_cache"
        },
        "outputs": {"output": {"slot": "cross_attn_scratch", "dtype": "fp32"}},
    },
    "cross_attn_norm": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "cross_q_proj": {
        "inputs": {"x": "main_stream"},
        "outputs": {"y": {"slot": "cross_q_scratch", "dtype": "fp32"}},
    },
    "cross_k_proj": {
        "inputs": {"x": "external:encoder_memory"},
        "outputs": {"y": {"slot": "cross_k_cache", "dtype": "fp32"}},
    },
    "cross_v_proj": {
        "inputs": {"x": "external:encoder_memory"},
        "outputs": {"y": {"slot": "cross_v_cache", "dtype": "fp32"}},
    },
    "cross_out_proj": {
        "inputs": {"x": "cross_attn_scratch"},
        "outputs": {"y": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "dense_embedding_lookup": {
        "inputs": {"token_ids": "external:token_ids"},
        "outputs": {"out": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "hyper_stream_expand": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "hyper_stream", "dtype": "fp32"}},
    },
    "hyper_mix_attn": {
        "inputs": {"hyper_input": "hyper_stream"},
        "outputs": {
            "mixed_output": {"slot": "main_stream", "dtype": "fp32"},
            "injection_output": {"slot": "attn_hyper_injection", "dtype": "fp32"},
        },
    },
    "hyper_inject_attn": {
        "inputs": {
            "hyper_input": "hyper_stream",
            "block_output": "main_stream",
            "injection_weight": "attn_hyper_injection",
        },
        "outputs": {"output": {"slot": "hyper_stream", "dtype": "fp32"}},
    },
    "hyper_mix_mlp": {
        "inputs": {"hyper_input": "hyper_stream"},
        "outputs": {
            "mixed_output": {"slot": "main_stream", "dtype": "fp32"},
            "injection_output": {"slot": "mlp_hyper_injection", "dtype": "fp32"},
        },
    },
    "hyper_inject_mlp": {
        "inputs": {
            "hyper_input": "hyper_stream",
            "block_output": "main_stream",
            "injection_weight": "mlp_hyper_injection",
        },
        "outputs": {"output": {"slot": "hyper_stream", "dtype": "fp32"}},
    },
    "hyper_mix_final": {
        "inputs": {"hyper_input": "hyper_stream"},
        "outputs": {"mixed_output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "ple_ngram_embed": {
        "inputs": {
            "token_ids": "external:token_ids",
            "token_state_in": "external:ple_token_state",
        },
        "outputs": {
            "embedding_output": {"slot": "ple_embedding", "dtype": "fp32"},
            "token_state_out": {"slot": "ple_token_state", "dtype": "fp32"},
        },
    },
    "ple_key_proj": {
        "inputs": {"x": "ple_embedding"},
        "outputs": {"y": {"slot": "ple_key", "dtype": "fp32"}},
    },
    "ple_value_proj": {
        "inputs": {"x": "ple_embedding"},
        "outputs": {"y": {"slot": "ple_value", "dtype": "fp32"}},
    },
    "ple_gate_conv_inject": {
        "inputs": {
            "hyper_input": "hyper_stream",
            "key_projected": "ple_key",
            "value_projected": "ple_value",
            "conv_state_in": "external:ple_conv_state",
        },
        "outputs": {
            "hyper_output": {"slot": "hyper_stream", "dtype": "fp32"},
            "conv_state_out": {"slot": "ple_conv_state", "dtype": "fp32"},
        },
    },
    "qsa_index_proj": {
        "inputs": {"x": "main_stream"},
        "outputs": {"y": {"slot": "qsa_index_projected", "dtype": "fp32"}},
    },
    "qsa_index_select": {
        "inputs": {
            "projected_qk": "qsa_index_projected",
            "index_key_cache_in": "external:qsa_index_key_cache",
        },
        "outputs": {
            "selected_indices": {"slot": "qsa_selected_indices", "dtype": "fp32"},
            "index_key_cache_out": {"slot": "qsa_index_key_cache", "dtype": "fp32"},
        },
    },
    "assistant_pre_projection": {
        "inputs": {"x": "backbone_stream"},
        "outputs": {"y": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "gemma4_per_layer_prepare": {
        "inputs": {"input": "main_stream", "tokens": "external:token_ids"},
        "outputs": {"per_layer_input": {"slot": "gemma4_per_layer_stream", "dtype": "fp32"}},
    },
    "patchify": {
        "inputs": {"image": "external:image_input"},
        "outputs": {"patches": {"slot": "patch_scratch", "dtype": "fp32"}},
    },
    "patch_projection_image": {
        "inputs": {"image": "external:image_input"},
        "outputs": {"y": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "patch_proj": {
        "inputs": {"x": "patch_scratch"},
        "outputs": {"y": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "patch_proj_aux": {
        "inputs": {"x": "patch_scratch"},
        "outputs": {"y": {"slot": "mlp_scratch", "dtype": "fp32"}},
    },
    "add_stream": {
        "inputs": {
            "a": "main_stream",
            "b": "mlp_scratch",
        },
        "outputs": {"out": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "position_embeddings": {
        "inputs": {"x": "main_stream"},
        "outputs": {"x": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "vision_position_ids": {
        "inputs": {},
        "outputs": {"positions": {"slot": "vision_positions", "dtype": "i32"}},
    },
    "position_ids_2d": {
        "inputs": {},
        "outputs": {"positions": {"slot": "vision_positions", "dtype": "i32"}},
    },
    "patch_bias_add": {
        "inputs": {"x": "main_stream"},
        "outputs": {"y": {"slot": "main_stream", "dtype": "fp32"}},
    },

    # Attention block
    "rmsnorm": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "layernorm": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "rwkv7_ln0": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "attn_norm": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "block_rmsnorm": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "layer_input", "dtype": "fp32"}},
    },
    "rwkv7_time_mix_shifts": {
        "inputs": {"x": "main_stream", "shift_in": "att_shift"},
        "outputs": {
            "xr": {"slot": "xr_lane", "dtype": "fp32"},
            "xw": {"slot": "xw_lane", "dtype": "fp32"},
            "xk": {"slot": "xk_lane", "dtype": "fp32"},
            "xv": {"slot": "xv_lane", "dtype": "fp32"},
            "xa": {"slot": "xa_lane", "dtype": "fp32"},
            "xg": {"slot": "xg_lane", "dtype": "fp32"},
            "shift_out": {"slot": "att_shift", "dtype": "fp32"},
        },
    },
    "rwkv7_r_proj": {
        "inputs": {"A": "xr_lane"},
        "outputs": {"C": {"slot": "r_vec", "dtype": "fp32"}},
    },
    "rwkv7_k_proj": {
        "inputs": {"A": "xk_lane"},
        "outputs": {"C": {"slot": "k_raw_vec", "dtype": "fp32"}},
    },
    "rwkv7_v_proj": {
        "inputs": {"A": "xv_lane"},
        "outputs": {"C": {"slot": "v_in_vec", "dtype": "fp32"}},
    },
    "rwkv7_lora_gates": {
        "inputs": {"xw": "xw_lane", "xa": "xa_lane", "xg": "xg_lane"},
        "outputs": {
            "w_log": {"slot": "w_log_vec", "dtype": "fp32"},
            "a_out": {"slot": "a_vec", "dtype": "fp32"},
            "g_out": {"slot": "g_vec", "dtype": "fp32"},
        },
    },
    "rwkv7_vgate_produce": {
        "inputs": {"v_in": "v_in_vec"},
        "outputs": {
            "v_out": {"slot": "v_mix_vec", "dtype": "fp32"},
            "v_first_out": {"slot": "v_first", "dtype": "fp32"},
        },
    },
    "rwkv7_vgate_vmix": {
        "inputs": {"v_in": "v_in_vec", "v_first": "v_first", "xv": "xv_lane"},
        "outputs": {
            "v_out": {"slot": "v_mix_vec", "dtype": "fp32"},
            "v_first_out": {"slot": "v_first", "dtype": "fp32"},
        },
    },
    "rwkv7_kk_factor": {
        "inputs": {"k": "k_raw_vec"},
        "outputs": {"kk_raw": {"slot": "kk_raw_vec", "dtype": "fp32"}},
    },
    "rwkv7_norm_kk": {
        "inputs": {"kk_in": "kk_raw_vec"},
        "outputs": {"kk_out": {"slot": "kk_vec", "dtype": "fp32"}},
    },
    "rwkv7_scale_k": {
        "inputs": {"k_in": "k_raw_vec", "a": "a_vec"},
        "outputs": {"k_out": {"slot": "k_scaled_vec", "dtype": "fp32"}},
    },
    "rwkv7_wkv_decode": {
        "inputs": {
            "r": "r_vec",
            "w_log": "w_log_vec",
            "k": "k_scaled_vec",
            "v": "v_mix_vec",
            "kk": "kk_vec",
            "a": "a_vec",
            "g": "g_vec",
            "state_in": "wkv",
        },
        "outputs": {
            "y": {"slot": "wkv_out", "dtype": "fp32"},
            "state_out": {"slot": "wkv", "dtype": "fp32"},
        },
    },
    "rwkv7_out_proj": {
        "inputs": {"A": "wkv_out"},
        "outputs": {"C": {"slot": "post_attention_stream", "dtype": "fp32"}},
    },
    "rwkv7_channelmix_decode": {
        "inputs": {"x": "main_stream", "shift_in": "ffn_shift"},
        "outputs": {
            "shift_out": {"slot": "ffn_shift", "dtype": "fp32"},
            "out": {"slot": "channelmix_output", "dtype": "fp32"},
        },
    },
    "post_attention_norm": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "ffn_norm": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "post_ffn_norm": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "gemma4_per_layer_embed": {
        "inputs": {"hidden": "main_stream", "per_layer_input": "gemma4_per_layer_stream"},
        "outputs": {"hidden": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "assistant_layer_scale": {
        "inputs": {"hidden": "main_stream"},
        "outputs": {"hidden": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "v_norm": {
        "inputs": {"input": "v_scratch"},
        "outputs": {"output": {"slot": "v_scratch", "dtype": "fp32"}},
    },
    "final_rmsnorm": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "unweighted_rmsnorm": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "assistant_post_projection": {
        "inputs": {"x": "main_stream"},
        "outputs": {"y": {"slot": "backbone_stream", "dtype": "fp32"}},
    },
    "final_logit_softcap": {
        "inputs": {"logits": "logits"},
        "outputs": {"logits": {"slot": "logits", "dtype": "fp32"}},
    },
    "final_logit_scale": {
        "inputs": {"logits": "logits"},
        "outputs": {"logits": {"slot": "logits", "dtype": "fp32"}},
    },
    "quantize_input_0": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream_q8", "dtype": "q8_0"}},
    },
    "quantize_input_1": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream_q8", "dtype": "q8_0"}},
    },
    "quantize_input_2": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream_q8", "dtype": "q8_0"}},
    },
    "activation_quantize": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream_q8", "dtype": "q8_k"}},
    },
    "residual_save": {
        "inputs": {"src": "main_stream"},
        "outputs": {"dst": {"slot": "residual", "dtype": "fp32"}},
    },
    "q_proj": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "q_scratch", "dtype": "fp32"}},
    },
    "qkv_packed_proj": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "qkv_packed", "dtype": "fp32"}},
    },
    "q_gate_proj": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "attn_q_gate_packed", "dtype": "fp32"}},
    },
    "attention_gate_projection": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "attn_gate", "dtype": "fp32"}},
    },
    "k_proj": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "k_scratch", "dtype": "fp32"}},
    },
    "v_proj": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "v_scratch", "dtype": "fp32"}},
    },
    "recurrent_qkv_proj": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "recurrent_qkv_packed", "dtype": "fp32"}},
    },
    "recurrent_gate_proj": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "recurrent_z", "dtype": "fp32"}},
    },
    "recurrent_alpha_proj": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "recurrent_alpha", "dtype": "fp32"}},
    },
    "recurrent_beta_proj": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "recurrent_beta", "dtype": "fp32"}},
    },
    "recurrent_split_qkv": {
        "inputs": {"packed_qkv": "recurrent_qkv_packed"},
        "outputs": {
            "q": {"slot": "recurrent_q_preconv", "dtype": "fp32"},
            "k": {"slot": "recurrent_k_preconv", "dtype": "fp32"},
            "v": {"slot": "recurrent_v_preconv", "dtype": "fp32"},
        },
    },
    "split_qkv_packed": {
        "inputs": {"packed_qkv": "qkv_packed"},
        "outputs": {
            "q": {"slot": "q_scratch", "dtype": "fp32"},
            "k": {"slot": "k_scratch", "dtype": "fp32"},
            "v": {"slot": "v_scratch", "dtype": "fp32"}
        }
    },
    "split_q_gate": {
        "inputs": {"packed_qg": "attn_q_gate_packed"},
        "outputs": {
            "q": {"slot": "q_scratch", "dtype": "fp32"},
            "gate": {"slot": "attn_gate", "dtype": "fp32"},
        },
    },
    "recurrent_dt_gate": {
        "inputs": {"alpha": "recurrent_alpha"},
        "outputs": {"gate": {"slot": "recurrent_g", "dtype": "fp32"}},
    },
    "recurrent_conv_state_update": {
        "inputs": {
            "state_in": "external:recurrent_conv_state",
            "q": "recurrent_q_preconv",
            "k": "recurrent_k_preconv",
            "v": "recurrent_v_preconv",
        },
        "outputs": {
            "conv_x": {"slot": "recurrent_conv_input", "dtype": "fp32"},
            "state_out": {"slot": "recurrent_conv_state_out", "dtype": "fp32"},
        },
    },
    "recurrent_ssm_conv": {
        "inputs": {"conv_x": "recurrent_conv_input"},
        "outputs": {"out": {"slot": "recurrent_conv_qkv_raw", "dtype": "fp32"}},
    },
    "recurrent_silu": {
        "inputs": {"x": "recurrent_conv_qkv_raw"},
        "outputs": {"out": {"slot": "recurrent_conv_qkv", "dtype": "fp32"}},
    },
    "recurrent_split_conv_qkv": {
        "inputs": {"packed_qkv": "recurrent_conv_qkv"},
        "outputs": {
            "q": {"slot": "recurrent_q", "dtype": "fp32"},
            "k": {"slot": "recurrent_k", "dtype": "fp32"},
            "v": {"slot": "recurrent_v", "dtype": "fp32"},
        },
    },
    "recurrent_qk_l2_norm": {
        "inputs": {"q": "recurrent_q", "k": "recurrent_k"},
        "outputs": {
            "q": {"slot": "recurrent_q", "dtype": "fp32"},
            "k": {"slot": "recurrent_k", "dtype": "fp32"},
        },
    },
    "recurrent_core": {
        "inputs": {
            "q": "recurrent_q",
            "k": "recurrent_k",
            "v": "recurrent_v",
            "g": "recurrent_g",
            "beta": "recurrent_beta",
            "state_in": "external:recurrent_ssm_state",
        },
        "outputs": {
            "out": {"slot": "recurrent_attn_out", "dtype": "fp32"},
            "state_out": {"slot": "recurrent_ssm_state_out", "dtype": "fp32"},
        },
    },
    "recurrent_norm_gate": {
        "inputs": {"x": "recurrent_attn_out", "gate": "recurrent_z"},
        "outputs": {"out": {"slot": "recurrent_normed", "dtype": "fp32"}},
    },
    "bias_add_q": {
        "inputs": {"x": "q_scratch"},
        "outputs": {"x": {"slot": "q_scratch", "dtype": "fp32"}},
    },
    "bias_add_k": {
        "inputs": {"x": "k_scratch"},
        "outputs": {"x": {"slot": "k_scratch", "dtype": "fp32"}},
    },
    "bias_add_v": {
        "inputs": {"x": "v_scratch"},
        "outputs": {"x": {"slot": "v_scratch", "dtype": "fp32"}},
    },
    "qk_norm": {
        "inputs": {"q": "q_scratch", "k": "k_scratch"},
        "outputs": {
            "q": {"slot": "q_scratch", "dtype": "fp32"},
            "k": {"slot": "k_scratch", "dtype": "fp32"},
        },
    },
    "q_norm": {
        "inputs": {"q": "q_scratch"},
        "outputs": {"q": {"slot": "q_scratch", "dtype": "fp32"}},
    },
    "rope_qk": {
        "inputs": {"q": "q_scratch", "k": "k_scratch"},
        "outputs": {
            "q": {"slot": "q_scratch", "dtype": "fp32"},
            "k": {"slot": "k_scratch", "dtype": "fp32"},
        },
    },
    "rope_q": {
        "inputs": {"q": "q_scratch"},
        "outputs": {"q": {"slot": "q_scratch", "dtype": "fp32"}},
    },
    "mrope_qk": {
        "inputs": {"q": "q_scratch", "k": "k_scratch", "positions": "vision_positions"},
        "outputs": {
            "q": {"slot": "q_scratch", "dtype": "fp32"},
            "k": {"slot": "k_scratch", "dtype": "fp32"},
        },
    },
    "kv_cache_store": {
        "inputs": {"k": "k_scratch", "v": "v_scratch"},
        "outputs": {
            "k_cache": {"slot": "kv_cache", "dtype": "fp32"},
            "v_cache": {"slot": "kv_cache", "dtype": "fp32"},
        },
    },
    "kv_cache_store_shared_q": {
        "inputs": {"q": "q_scratch"},
        "outputs": {
            "k_cache": {"slot": "kv_cache", "dtype": "fp32"},
            "v_cache": {"slot": "kv_cache", "dtype": "fp32"},
        },
    },
    "attn": {
        "inputs": {"q": "q_scratch", "k": "kv_cache", "v": "kv_cache"},
        "outputs": {"out": {"slot": "attn_scratch", "dtype": "fp32"}},
    },
    "attn_sliding": {
        "inputs": {"q": "q_scratch", "k": "kv_cache", "v": "kv_cache"},
        "outputs": {"out": {"slot": "attn_scratch", "dtype": "fp32"}},
    },
    "qsa_attention": {
        "inputs": {
            "query": "q_scratch",
            "key_cache": "kv_cache",
            "value_cache": "kv_cache",
            "selected_indices": "qsa_selected_indices",
        },
        "outputs": {"output": {"slot": "attn_scratch", "dtype": "fp32"}},
    },
    "attn_shared_kv": {
        "inputs": {"q": "q_scratch"},
        "outputs": {"out": {"slot": "attn_scratch", "dtype": "fp32"}},
    },
    "attn_sliding_shared_kv": {
        "inputs": {"q": "q_scratch"},
        "outputs": {"out": {"slot": "attn_scratch", "dtype": "fp32"}},
    },
    "attn_gate_sigmoid_mul": {
        "inputs": {"x": "attn_scratch", "gate": "attn_gate"},
        "outputs": {"out": {"slot": "attn_scratch", "dtype": "fp32"}},
    },
    "qk_norm_no_weight_scaled": {
        "inputs": {"q": "q_scratch", "k": "k_scratch"},
        "outputs": {
            "q": {"slot": "q_scratch", "dtype": "fp32"},
            "k": {"slot": "k_scratch", "dtype": "fp32"},
        },
    },
    "attn_gate_softplus_mul": {
        "inputs": {"x": "attn_scratch", "gate": "attn_gate"},
        "outputs": {"out": {"slot": "attn_scratch", "dtype": "fp32"}},
    },
    "quantize_recurrent_out_proj_input": {
        "inputs": {"input": "recurrent_normed"},
        "outputs": {"output": {"slot": "main_stream_q8", "dtype": "q8_0"}},
    },
    "quantize_out_proj_input": {
        "inputs": {"input": "attn_scratch"},
        "outputs": {"output": {"slot": "main_stream_q8", "dtype": "q8_0"}},
    },
    "out_proj": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "recurrent_out_proj": {
        # Recurrent output projection is part of the recurrent branch, not the
        # main-stream attention/MLP path. Keep the logical stitch contract
        # anchored to recurrent_normed here; if a selected kernel later needs a
        # quantized activation view, that remap must happen through the generic
        # kernel-activation override path rather than hard-coded family logic.
        "inputs": {"x": "recurrent_normed"},
        "outputs": {"y": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "bias_add": {
        "inputs": {"x": "main_stream"},
        "outputs": {"x": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "residual_add": {
        "inputs": {
            "a": "main_stream",   # Current stream (from out_proj/bias_add)
            "b": "residual",      # Saved residual
        },
        "outputs": {"out": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "moe_router": {
        "inputs": {"x": "layer_input"},
        "outputs": {"y": {"slot": "mlp_scratch", "dtype": "fp32"}},
    },
    "full_softmax_topk_router": {
        "inputs": {"logits": "mlp_scratch"},
        "outputs": {
            "indices": {"slot": "q_scratch", "dtype": "i32"},
            "weights": {"slot": "k_scratch", "dtype": "fp32"},
        },
    },
    "routed_softcapped_experts_checked": {
        "inputs": {"hidden": "external:hidden", "ids": "external:ids",
                   "route_weights": "external:route_weights", "expert_slots": "external:expert_slots"},
        "outputs": {"expert_output": {"slot": "expert_output", "dtype": "fp32"},
                    "output": {"slot": "mixture", "dtype": "fp32"}},
    },
    "linear_rows_iq1_s_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "projected", "dtype": "fp32"}},
    },
    "linear_rows_iq2_xxs_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "projected", "dtype": "fp32"}},
    },
    "linear_rows_iq3_xxs_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "projected", "dtype": "fp32"}},
    },
    "linear_rows_q8_0_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "projected", "dtype": "fp32"}},
    },
    "linear_rows_q4_k_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "projected", "dtype": "fp32"}},
    },
    "linear_rows_q4_k_q8_k_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "projected", "dtype": "fp32"}},
    },
    "linear_rows_q6_k_q8_k_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "projected", "dtype": "fp32"}},
    },
    "linear_rows_q6_k_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "projected", "dtype": "fp32"}},
    },
    "concat_feature_rows_checked": {
        "inputs": {"left": "external:left", "right": "external:right"},
        "outputs": {"output": {"slot": "joined", "dtype": "fp32"}},
    },
    "rms_pair_concat_rows_checked": {
        "inputs": {"left": "external:left", "right": "external:right"},
        "outputs": {"output": {"slot": "joined", "dtype": "fp32"}},
    },
    "message_control_rows_checked": {
        "inputs": {"input": "external:input", "message": "external:message",
                   "forget": "external:forget", "gain": "external:gain"},
        "outputs": {"output": {"slot": "controlled", "dtype": "fp32"}},
    },
    "depth_residual_mix_checked": {
        "inputs": {"bank": "external:bank", "current": "external:current"},
        "outputs": {"output": {"slot": "depth_mixed", "dtype": "fp32"}},
    },
    "scaled_head_l2_clip_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "heads_clipped", "dtype": "fp32"}},
    },
    "sigmoid_gate_rows_checked": {
        "inputs": {"input": "external:input", "gate": "external:gate"},
        "outputs": {"output": {"slot": "sigmoid_gated", "dtype": "fp32"}},
    },
    "wide_read_rms_checked": {
        "inputs": {"streams": "external:streams"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "wide_write_checked": {
        "inputs": {"streams": "external:streams", "update": "external:update"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "bf16_matvec_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "bf16_logits_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "clamped_relu2_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "causal_silu_step_checked": {
        "inputs": {"input": "external:input", "history": "external:history"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}, "next_history": {"slot": "next_history", "dtype": "fp32"}},
    },
    "multi_delta_step_checked": {
        "inputs": {"query": "external:query", "keys": "external:keys", "values": "external:values", "beta": "external:beta", "decay": "external:decay", "gate": "external:gate", "state": "external:state"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}, "next_state": {"slot": "next_state", "dtype": "fp32"}},
    },
    "causal_mqa_step_checked": {
        "inputs": {"query": "external:query", "key": "external:key", "value": "external:value", "cache": "external:cache", "position": "external:position"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}, "next_cache": {"slot": "next_cache", "dtype": "fp32"}},
    },
    "bf16_affine_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "yarn_qkv_checked": {
        "inputs": {"packed": "external:packed", "position": "external:position"},
        "outputs": {"rotated": {"slot": "rotated", "dtype": "fp32"}},
    },
    "sink_gqa_step_checked": {
        "inputs": {"packed": "external:packed", "cache": "external:cache", "position": "external:position"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}, "next_cache": {"slot": "next_cache", "dtype": "fp32"}},
    },
    "selected_softmax_checked": {
        "inputs": {"scores": "external:scores"},
        "outputs": {"indices": {"slot": "indices", "dtype": "i32"}, "routes": {"slot": "routes", "dtype": "fp32"}},
    },
    "routed_mxfp4_swiglu_checked": {
        "inputs": {"input": "external:input", "indices": "external:indices", "routes": "external:routes"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "rms_then_scale_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "gated_fir_checked": {
        "inputs": {"input": "external:input", "state": "external:state"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}, "next_state": {"slot": "next_state", "dtype": "fp32"}},
    },
    "bf16_swiglu_checked": {
        "inputs": {"gate": "external:gate", "linear": "external:linear"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "split_rope_pack_checked": {
        "inputs": {"query": "external:query", "key": "external:key", "value": "external:value", "position": "external:position"},
        "outputs": {"packed": {"slot": "packed", "dtype": "fp32"}},
    },
    "plain_gqa_step_checked": {
        "inputs": {"packed": "external:packed", "cache": "external:cache", "position": "external:position"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}, "next_cache": {"slot": "next_cache", "dtype": "fp32"}},
    },
    "block_e4m3_matvec_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "channel_delta_step_checked": {
        "inputs": {"query": "external:query", "key": "external:key", "value": "external:value", "forget": "external:forget", "beta": "external:beta", "gate": "external:gate", "state": "external:state"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}, "candidate": {"slot": "candidate", "dtype": "fp32"}},
    },
    "clamped_swiglu_rows_checked": {
        "inputs": {"gate": "external:gate", "up": "external:up"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "conv4_silu_step_checked": {
        "inputs": {"input": "external:input", "history": "external:history"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}, "candidate": {"slot": "candidate", "dtype": "fp32"}},
    },
    "grouped_sigmoid_router_checked": {
        "inputs": {"logits": "external:logits"},
        "outputs": {"indices": {"slot": "indices", "dtype": "i32"}, "weights": {"slot": "weights", "dtype": "fp32"}},
    },
    "mla_interleaved_step_checked": {
        "inputs": {"query": "external:query", "features": "external:features", "projected": "external:projected", "gate": "external:gate", "position": "external:position", "cache": "external:cache"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}, "candidate": {"slot": "candidate", "dtype": "fp32"}},
    },
    "rms_prefix_f32_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "weighted_residual_checked": {
        "inputs": {"base": "external:base", "input": "external:input", "gain": "external:gain"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "rms_prefix_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "full_softmax_topk_checked": {
        "inputs": {"scores": "external:scores"},
        "outputs": {"indices": {"slot": "indices", "dtype": "i32"}, "routes": {"slot": "routes", "dtype": "fp32"}},
    },
    "routed_bf16_swiglu_checked": {
        "inputs": {"input": "external:input", "indices": "external:indices", "routes": "external:routes"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "mla_yarn_step_checked": {
        "inputs": {"raw_query": "external:raw_query", "latent": "external:latent", "expanded": "external:expanded", "cache": "external:cache", "position": "external:position"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}, "next_cache": {"slot": "next_cache", "dtype": "fp32"}},
    },
    "partial_interleaved_rope_checked": {
        "inputs": {"query": "external:query", "key": "external:key", "value": "external:value", "position": "external:position"},
        "outputs": {"packed": {"slot": "packed", "dtype": "fp32"}},
    },
    "packed_swiglu_checked": {
        "inputs": {"pair": "external:pair"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "latent_mxfp4_checked": {
        "inputs": {"input": "external:input", "indices": "external:indices", "routes": "external:routes"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "residual_add_bf16_checked": {
        "inputs": {"left": "external:left", "right": "external:right"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "rms_bf16_weight_checked": {
        "inputs": {"input": "external:input"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "bf16_token_lookup_checked": {
        "inputs": {"token": "external:token"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "pair_concat_checked": {
        "inputs": {"left": "external:left", "right": "external:right"},
        "outputs": {"output": {"slot": "output", "dtype": "fp32"}},
    },
    "sigmoid_topk_router_checked": {
        "inputs": {"logits": "external:logits", "bias": "external:bias"},
        "outputs": {"indices": {"slot": "indices", "dtype": "i32"},
                    "weights": {"slot": "weights", "dtype": "fp32"}},
    },
    "group_limited_topk_router": {
        "inputs": {"scores": "mlp_scratch"},
        "outputs": {
            "indices": {"slot": "q_scratch", "dtype": "i32"},
            "weights": {"slot": "k_scratch", "dtype": "fp32"},
        },
    },
    "moe_relu2_expert_mlp": {
        "inputs": {
            "hidden": "layer_input",
            "indices": "q_scratch",
            "routing_weights": "k_scratch",
        },
        "outputs": {"output": {"slot": "mlp_scratch", "dtype": "fp32"}},
    },
    "shared_relu2_expert_mlp": {
        "inputs": {
            "hidden": "layer_input",
            "routed": "mlp_scratch",
        },
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "kv_a_proj": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "compressed_kv", "dtype": "fp32"}},
    },
    "kv_a_layernorm": {
        "inputs": {"input": "compressed_kv"},
        "outputs": {"output": {"slot": "compressed_kv_normed", "dtype": "fp32"}},
    },
    "kv_lora_decompress": {
        "inputs": {"compressed_kv": "compressed_kv_normed"},
        "outputs": {
            "k_nope": {"slot": "k_nope", "dtype": "fp32"},
            "value": {"slot": "v_scratch", "dtype": "fp32"},
        },
    },
    "partial_rope_concat": {
        "inputs": {"q_packed": "q_scratch", "k_nope": "k_nope", "kv_a_packed": "compressed_kv"},
        "outputs": {
            "query": {"slot": "q_scratch", "dtype": "fp32"},
            "key": {"slot": "k_scratch", "dtype": "fp32"},
        },
    },
    "mla_attention": {
        "inputs": {"q": "q_scratch", "k": "k_scratch", "v": "v_scratch"},
        "outputs": {"out": {"slot": "attn_scratch", "dtype": "fp32"}},
    },
    "moe_swiglu_expert_mlp": {
        "inputs": {
            "hidden": "layer_input",
            "indices": "q_scratch",
            "routing_weights": "k_scratch",
        },
        "outputs": {"output": {"slot": "mlp_scratch", "dtype": "fp32"}},
    },
    "moe_swiglu_packed_expert_mlp": {
        "inputs": {
            "hidden": "layer_input",
            "indices": "q_scratch",
            "routing_weights": "k_scratch",
        },
        "outputs": {"output": {"slot": "mlp_scratch", "dtype": "fp32"}},
    },
    "shared_swiglu_expert_mlp": {
        "inputs": {
            "hidden": "layer_input",
            "routed": "mlp_scratch",
        },
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "gated_shared_swiglu_expert_mlp": {
        "inputs": {
            "hidden": "layer_input",
            "routed": "mlp_scratch",
        },
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },

    "mamba_in_proj": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "recurrent_packed", "dtype": "fp32"}},
    },
    "mamba_in_proj_split": {
        "inputs": {"projected": "recurrent_packed"},
        "outputs": {
            "gate": {"slot": "recurrent_z", "dtype": "fp32"},
            "hidden_bc": {"slot": "recurrent_conv_qkv", "dtype": "fp32"},
            "dt": {"slot": "recurrent_g", "dtype": "fp32"},
        },
    },
    "mamba_dt_softplus": {
        "inputs": {"dt": "recurrent_g"},
        "outputs": {"dt_out": {"slot": "recurrent_g", "dtype": "fp32"}},
    },
    "mamba_conv1d_silu": {
        "inputs": {
            "state_in": "recurrent_conv_state",
            "x": "recurrent_conv_qkv",
        },
        "outputs": {
            "conv_out": {"slot": "recurrent_conv_qkv", "dtype": "fp32"},
            "state_out": {"slot": "recurrent_conv_state", "dtype": "fp32"},
        },
    },
    "mamba_selective_scan": {
        "inputs": {
            "state_init": "recurrent_ssm_state",
            "x": "recurrent_conv_qkv",
            "dt": "recurrent_g",
            "B": "recurrent_conv_qkv",
            "C": "recurrent_conv_qkv",
        },
        "outputs": {
            "state_out": {"slot": "recurrent_ssm_state", "dtype": "fp32"},
            "y": {"slot": "recurrent_v", "dtype": "fp32"},
        },
    },
    "mamba_rmsnorm_gate": {
        "inputs": {"x": "recurrent_v", "gate": "recurrent_z"},
        "outputs": {"out": {"slot": "recurrent_normed", "dtype": "fp32"}},
    },
    "quantize_mamba_out_proj_input": {
        "inputs": {"input": "recurrent_normed"},
        "outputs": {"output": {"slot": "main_stream_q8", "dtype": "q8_k"}},
    },
    "mamba_out_proj": {
        "inputs": {"x": "recurrent_normed"},
        "outputs": {"y": {"slot": "main_stream", "dtype": "fp32"}},
    },

    # MLP block
    "mlp_gate_up": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "mlp_scratch", "dtype": "fp32"}},
    },
    "mlp_up": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "mlp_scratch", "dtype": "fp32"}},
    },
    "bias_add_mlp": {
        "inputs": {"x": "mlp_scratch"},
        "outputs": {"x": {"slot": "mlp_scratch", "dtype": "fp32"}},
    },
    "silu_mul": {
        "inputs": {"x": "mlp_scratch"},
        "outputs": {"out": {"slot": "mlp_scratch", "dtype": "fp32"}},  # In-place
    },
    "geglu": {
        "inputs": {"x": "mlp_scratch"},
        "outputs": {"out": {"slot": "mlp_scratch", "dtype": "fp32"}},  # In-place
    },
    "gelu": {
        "inputs": {"x": "mlp_scratch"},
        "outputs": {"out": {"slot": "mlp_scratch", "dtype": "fp32"}},  # In-place
    },
    "relu2": {
        "inputs": {"x": "mlp_scratch"},
        "outputs": {"out": {"slot": "mlp_scratch", "dtype": "fp32"}},  # In-place
    },
    "quantize_mlp_down_input": {
        "inputs": {"input": "mlp_scratch"},
        "outputs": {"output": {"slot": "main_stream_q8", "dtype": "q8_k"}},
    },
    "mlp_down": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "spatial_merge": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "projector_prep": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "branch_spatial_merge": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "branch_stream", "dtype": "fp32"}},
    },
    "branch_layernorm": {
        "inputs": {"input": "branch_stream"},
        "outputs": {"output": {"slot": "branch_normed", "dtype": "fp32"}},
    },
    "projector_fc1": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "mlp_scratch", "dtype": "fp32"}},
    },
    "projector_gelu": {
        "inputs": {"x": "mlp_scratch"},
        "outputs": {"out": {"slot": "mlp_scratch", "dtype": "fp32"}},
    },
    "projector_fc2": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "main_stream", "dtype": "fp32"}},
    },
    "branch_fc1": {
        "inputs": {"x": "branch_normed"},
        "outputs": {"y": {"slot": "branch_mlp", "dtype": "fp32"}},
    },
    "branch_gelu": {
        "inputs": {"x": "branch_mlp"},
        "outputs": {"out": {"slot": "branch_mlp", "dtype": "fp32"}},
    },
    "branch_fc2": {
        "inputs": {"x": "branch_mlp"},
        "outputs": {"y": {"slot": "branch_collect", "dtype": "fp32"}},
    },
    "branch_concat": {
        "inputs": {
            "main_input": "main_stream",
            "branch_input": "branch_collect",
        },
        "outputs": {"output": {"slot": "vision_output", "dtype": "fp32"}},
    },

    # Footer ops
    "quantize_final_output": {
        "inputs": {"input": "main_stream"},
        "outputs": {"output": {"slot": "main_stream_q8", "dtype": "q8_0"}},
    },
    "logits": {
        "inputs": {"x": "main_stream_q8"},
        "outputs": {"y": {"slot": "logits", "dtype": "fp32"}},
    },
}
