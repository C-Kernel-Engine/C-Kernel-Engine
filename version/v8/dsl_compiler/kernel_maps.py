"""Logical kernel mappings and weight binding tables."""

import copy
from typing import List, Dict, Any, Optional
from validate_circuit_interfaces_v8 import resolve_template_graph_slots

from .dataflow import OP_DATAFLOW


def provider_operations(op: str, phase: Optional[str] = None) -> tuple[str, ...]:
    """Concrete provider families for a logical operation, shared by validation and selection."""
    if op != "matmul":
        return (op,)
    if phase is None:
        return ("gemv", "gemm")
    return ("gemv" if phase == "decode" else "gemm",)


# Template Op → Kernel Op Mapping
# This is the single source of truth for how template ops map to kernel registry ops.
# Keep this mapping semantic, not architecture-named: the builder should only see
# declared operations to lower and kernels to stitch, regardless of whether the
# source model is dense, recurrent, DeepStack-style, MoE, SSM, or something else.
# Note: "matmul" is a logical op that maps to gemv (decode) or gemm (prefill) based on mode
TEMPLATE_TO_KERNEL_OP = {
    "video_space_to_depth_f32_checked": "video_space_to_depth_f32_checked",
    "video_depth_to_space_f32_checked": "video_depth_to_space_f32_checked",
    "silu_flat_f32_checked": "silu_flat_f32_checked",
    "scale_shift_rows_f32_checked": "scale_shift_rows_f32_checked",
    "rotary_pairs_f32_checked": "rotary_pairs_f32_checked",
    "mean_rows_f32_checked": "mean_rows_f32_checked",
    "prefix_mask_ranges_i32": "prefix_mask_ranges_i32",
    "l2_normalize_rows_f32": "l2_normalize_rows_f32",
    "gelu_tanh_mul_f32_checked": "gelu_tanh_mul_f32_checked",
    "frame_group_norm_f32_checked": "frame_group_norm_f32_checked",
    "euler_update_f32_checked": "euler_update_f32_checked",
    "concat_flat_f32_checked": "concat_flat_f32_checked",
    "column_slice_f32_checked": "column_slice_f32_checked",
    "causal_replicate_volume_columns_f32_checked": "causal_replicate_volume_columns_f32_checked",
    "attention_additive_bias_f32_checked": "attention_additive_bias_f32_checked",
    "adaptive_scale_rows_f32_checked": "adaptive_scale_rows_f32_checked",
    "adaptive_residual_rows_f32_checked": "adaptive_residual_rows_f32_checked",
    "layernorm_rows_param_checked": "layernorm",
    "audio_conv1d_checked": "audio_conv1d_checked",
    "audio_conv1d_depthwise_checked": "audio_conv1d_depthwise_checked",
    "audio_glu": "audio_glu",
    "audio_conv1d_dilated_checked": "audio_conv1d_dilated_checked",
    "sinusoidal_features_checked": "sinusoidal_features_checked",
    "sinusoidal_constant_tables_checked": "sinusoidal_constant_tables_checked",
    "rope_pairwise_rows_checked": "rope_pairwise_rows_checked",
    "rope_split_rows_checked": "rope_split_rows_checked",
    "rope_split_partial_position_checked": "rope_split_partial_position_checked",
    "rope_split_yarn_position_checked": "rope_split_yarn_position_checked",
    "grouped_sigmoid_router_checked": "grouped_sigmoid_router_checked",
    "audio_noise_counter_gaussian": "audio_noise_counter_gaussian",
    "audio_spectrum_cartesian_checked": "audio_spectrum_cartesian_checked",
    "audio_istft_complex_window_checked": "audio_istft_complex_window_checked",
    "audio_upsample_linear_checked": "audio_upsample_linear_checked",
    "audio_upsample_nearest_checked": "audio_upsample_nearest_checked",
    "audio_conv_transpose1d_depthwise_checked": "audio_conv_transpose1d_depthwise_checked",
    "audio_conv_transpose1d_dense_checked": "audio_conv_transpose1d_dense_checked",
    "audio_conv_transpose1d_dense_crop_right_checked": "audio_conv_transpose1d_dense_crop_right_checked",
    "audio_reflect_pad1d_left_checked": "audio_reflect_pad1d_left_checked",
    "audio_zero_pad1d_left_checked": "audio_zero_pad1d_left_checked",
    "transpose_strided_checked": "transpose_strided_checked",
    "leaky_relu_strided_checked": "leaky_relu_strided_checked",
    "silu_strided_checked": "silu_strided_checked",
    "rmsnorm_rows_checked": "rmsnorm_rows_checked",
    "linear_rows_checked_no_bias": "linear_rows_checked_no_bias",
    "linear_rows_no_bias_fma_lanes8": "linear_rows_checked_no_bias",
    "linear_rows_bias_scalar_fp64": "linear_rows_checked",
    "rope_pairwise_explicit_tables_fp32": "rope_pairwise_rows_checked",
    "attention_full_token_major_scalar_fp64": "attention_full_token_major_checked",
    "linear_rows_no_bias_scalar_fp64": "linear_rows_checked_no_bias",
    "linear_modelopt_e4m3fn_fp64": "linear_rows_checked_no_bias",
    "linear_modelopt_nvfp4_fp64": "linear_rows_checked_no_bias",
    "token_head_layout_checked": "token_head_layout_checked",
    "add_rows_checked": "add_rows_checked",
    "threshold_rows_checked": "threshold_rows_checked",
    "round_rows_fp16_checked": "round_rows_fp16_checked",
    "multiply_add_rows_checked": "multiply_add_rows_checked",
    "indexed_sum_rows_checked": "indexed_sum_rows_checked",
    "silu_mul_rows_checked": "silu_mul_rows_checked",
    "softcapped_swiglu_rows_checked": "softcapped_swiglu_rows_checked",
    "clamped_swiglu_rows_checked": "clamped_swiglu_rows_checked",
    "manifold_post4_checked": "manifold_post4_checked",
    "manifold_pre4_checked": "manifold_pre4_checked",
    "compressed_window_step_checked": "compressed_window_step_checked",
    "compressed_window_step_mx_checked": "compressed_window_step_mx_checked",
    "routed_packed_clamped_checked": "routed_packed_clamped_checked",
    "stream_projection4_checked": "stream_projection4_checked",
    "stream_rescale4_checked": "stream_rescale4_checked",
    "stream_readout4_checked": "stream_readout4_checked",
    "embedding_streams4_checked": "embedding_streams4_checked",
    "routed_clamped_bank_checked": "routed_clamped_bank_checked",
    "manifold_coefficients4_checked": "manifold_coefficients4_checked",
    "rope_qk_bounded": "rope_qk_bounded",
    "attention_causal_bounded": "attention_causal_bounded",
    "rmsnorm_f32_square_f64_sum_rows_checked": "rmsnorm_f32_square_f64_sum_rows_checked",
    "embedding_lookup_q8_0_checked": "embedding_lookup_q8_0_checked",
    "embedding_lookup_q4_k_checked": "embedding_lookup_q4_k_checked",
    "embedding_lookup_q5_k_checked": "embedding_lookup_q5_k_checked",
    "copy_last_row_checked": "copy_last_row_checked",
    "softcap_logits_checked": "softcap_logits_checked",
    "log_position_scale_rows_checked": "log_position_scale_rows_checked",
    "causal_dynamic_depthwise_residual_checked": "causal_dynamic_depthwise_residual_checked",
    "causal_depthwise_residual_checked": "causal_depthwise_residual_checked",
    "kv_cache_l2_rms_append_checked": "kv_cache_l2_rms_append_checked",
    "gqa_relative_sink_checked": "gqa_relative_sink_checked",
    "kv_cache_seed_checked": "kv_cache_seed_checked",
    "attention_decode_append_checked": "attention_decode_append_checked",
    "deltanet_rows_checked": "deltanet_rows_checked",
    "attention_sliding_bounded": "attention_sliding_bounded",
    "channel_scale_rows_checked": "channel_scale_rows_checked",
    "feature_concat_broadcast_rows": "feature_concat_broadcast_rows",
    "audio_lstm_bidirectional_scan": "audio_lstm",
    "audio_adaptive_layer_norm": "audio_adaptive_layer_norm",
    "audio_adain_instance_norm": "audio_adain_instance_norm",
    "audio_scaled_residual_add": "audio_scaled_residual_add",
    "audio_scaled_sum_strided_checked": "audio_scaled_sum_strided_checked",
    "audio_concat_channels_checked": "audio_concat_channels_checked",
    "audio_conv2d": "audio_conv2d",
    "image_nearest2x_chw_checked": "image_nearest2x_chw_checked",
    "image_sigmoid_checked": "image_sigmoid_checked",
    "image_conv_hwc_f32_checked": "image_conv_hwc_f32_checked",
    "image_nearest2x_hwc_f32_checked": "image_nearest2x_hwc_f32_checked",
    "image_concat_hwc_f32_checked": "image_concat_hwc_f32_checked",
    "affine_qdq_u8_checked": "affine_qdq_u8_checked",
    "affine_pointwise_u8_i8_checked": "affine_pointwise_u8_i8_checked",
    "affine_quantize_f32_u8_checked": "affine_quantize_f32_u8_checked",
    "affine_add_u8_checked": "affine_add_u8_checked",
    "affine_dequantize_pc_u8_f32_checked": "affine_dequantize_pc_u8_f32_checked",
    "affine_pointwise_u8_i8_u8_checked": "affine_pointwise_u8_i8_u8_checked",
    "affine_spatial_u8_i8_u8_checked": "affine_spatial_u8_i8_u8_checked",
    "tensor_axis": "tensor_axis",
    "tensor_binary": "tensor_binary",
    "tensor_constant": "tensor_constant",
    "tensor_conv": "tensor_conv",
    "tensor_expand": "tensor_expand",
    "tensor_join": "tensor_join",
    "tensor_swoosh": "tensor_swoosh",
    "tensor_biasnorm": "tensor_biasnorm",
    "tensor_q4_a8": "tensor_q4_a8",
    "tensor_q8_a8": "tensor_q8_a8",
    "tensor_group4": "tensor_group4",
    "tensor_window_probs": "tensor_window_probs",
    "tensor_relative_probs": "tensor_relative_probs",
    "tensor_head_mix": "tensor_head_mix",
    "tensor_split_gate": "tensor_split_gate",
    "tensor_edge_conv": "tensor_edge_conv",
    "tensor_channel_copy": "tensor_channel_copy",
    "tensor_bypass": "tensor_bypass",
    "tensor_pool_logits": "tensor_pool_logits",
    "tensor_log_position": "tensor_log_position",
    "tensor_transducer_step": "tensor_transducer_step",
    "tensor_tanh": "tensor_tanh",
    "tensor_mm": "tensor_mm",
    "tensor_pick": "tensor_pick",
    "tensor_pool": "tensor_pool",
    "tensor_select": "tensor_select",
    "tensor_unary": "tensor_unary",
    "ctc_top1_confidence_checked": "ctc_top1_confidence_checked",
    "attention_full_token_major_checked": "attention_full_token_major_checked",
    "linear_rows_checked": "linear_rows_checked",
    "clip_strided_checked": "clip_strided_checked",
    "tanh_strided_checked": "tanh_strided_checked",
    "elu_strided_checked": "elu_strided_checked",
    "audio_snake_strided_checked": "audio_snake_strided_checked",
    "audio_filterbank_project": "audio_filterbank_project",
    "audio_overlap_add": "audio_overlap_add",
    "audio_hybrid_basis": "audio_hybrid_basis",
    "audio_frequency_invert": "audio_frequency_invert",
    "audio_alaw_decode": "audio_alaw_decode",
    "audio_mulaw_decode": "audio_mulaw_decode",
    "audio_pcm16le_encode": "audio_pcm16le_encode",
    "audio_stereo_mean": "audio_stereo_mean",
    "audio_mid_side": "audio_mid_side",
    "audio_power_four_thirds": "audio_power_four_thirds",
    "audio_alias_butterfly": "audio_alias_butterfly",
    "audio_polyphase_window": "audio_polyphase_window",
    "audio_snake_beta_strided_checked": "audio_snake_beta_strided_checked",
    "embedding_three_table_layer_norm": "embedding_three_table_layer_norm",
    "embedding_lookup_checked": "embedding_lookup_checked",
    "embedding_lookup_token_major_checked": "embedding_lookup_token_major_checked",
    "argmax_last_row_checked": "argmax_last_row_checked",
    "select_next_id_checked": "select_next_id_checked",
    "repetition_penalty_last_row_checked": "repetition_penalty_last_row_checked",
    "concat_i32_checked": "concat_i32_checked",
    "copy_i32_span_checked": "copy_i32_span_checked",
    "broadcast_add_rows_checked": "broadcast_add_rows_checked",
    "indexed_pair_features_checked": "indexed_pair_features_checked",
    "indexed_cosine_rows_checked": "indexed_cosine_rows_checked",
    "indexed_scaled_dot_rows_checked": "indexed_scaled_dot_rows_checked",
    "scalar_exp_clamped_checked": "scalar_exp_clamped_checked",
    "scalar_sigmoid_checked": "scalar_sigmoid_checked",
    "scale_vector_checked": "scale_vector_checked",
    "indexed_pair_features_backward_checked": "indexed_pair_features_backward_checked",
    "indexed_normalized_dot_backward_checked": "indexed_normalized_dot_backward_checked",
    "indexed_cosine_rows_backward_checked": "indexed_cosine_rows_backward_checked",
    "token_span_mean_backward_checked": "token_span_mean_backward_checked",
    "gelu_erf_backward_checked": "gelu_erf_backward_checked",
    "grouped_weighted_rows_backward_checked": "grouped_weighted_rows_backward_checked",
    "grouped_softmax_weighted_rows_checked": "grouped_softmax_weighted_rows_checked",
    "calibrated_prefix_softmax_rows_checked": "calibrated_prefix_softmax_rows_checked",
    "prefix_softmax_rows_checked": "prefix_softmax_rows_checked",
    "token_span_mean_checked": "token_span_mean_checked",
    "last_valid_row_checked": "last_valid_row_checked",
    "expand_group_row_indices_checked": "expand_group_row_indices_checked",
    "attention_cross_token_major_checked": "attention_cross_token_major_checked",
    "linear_rows_bf16_checked": "linear_rows_bf16_checked",
    "indexed_linear_rows_bf16_checked": "indexed_linear_rows_bf16_checked",
    "channel_l2_scale_bf16_checked": "channel_l2_scale_bf16_checked",
    "silu_bf16_checked": "silu_bf16_checked",
    "video_block_mean_bf16_checked": "video_block_mean_bf16_checked",
    "video_temporal_stride_bf16_checked": "video_temporal_stride_bf16_checked",
    "video_spatial_attention_bf16_checked": "video_spatial_attention_bf16_checked",
    "video_mean_patch_rows_bf16_checked": "video_mean_patch_rows_bf16_checked",
    "video_spatial_conv2d_bf16_checked": "video_spatial_conv2d_bf16_checked",
    "video_causal_conv3d_bf16_checked": "video_causal_conv3d_bf16_checked",
    "conv1d_token_major_bf16_checked": "conv1d_token_major_bf16_checked",
    "gqa_mix_l2_bf16_checked": "gqa_mix_l2_bf16_checked",
    "affine_residual_bf16_f32_checked": "affine_residual_bf16_f32_checked",
    "softmax_top1_router_bf16_checked": "softmax_top1_router_bf16_checked",
    "video_space_to_depth_bf16_checked": "video_space_to_depth_bf16_checked",
    "gather_rows_bf16_checked": "gather_rows_bf16_checked",
    "relative_position_terms_bf16_checked": "relative_position_terms_bf16_checked",
    "attention_spatial_terms_bf16_checked": "attention_spatial_terms_bf16_checked",
    "spatial_window_layout_bf16_checked": "spatial_window_layout_bf16_checked",
    "spatial_window_layout_f32_checked": "spatial_window_layout_f32_checked",
    "linear_rows_bias_bf16_checked": "linear_rows_bias_bf16_checked",
    "linear_rows_dynamic_bias_bf16_checked": "linear_rows_dynamic_bias_bf16_checked",
    "speculative_prefix_bf16_checked": "speculative_prefix_bf16_checked",
    "speculative_acceptance_window": "speculative_acceptance_window",
    "window_qkv_split_bf16_checked": "window_qkv_split_bf16_checked",
    "image_masked_replace_rgba8_checked": "image_masked_replace_rgba8_checked",
    "image_patchify_rgb8_bf16_checked": "image_patchify_rgb8_bf16_checked",
    "frame_token_grid_bf16_checked": "frame_token_grid_bf16_checked",
    "spatial_im2rows_bf16_checked": "spatial_im2rows_bf16_checked",
    "layernorm_rows_step_bf16_checked": "layernorm_rows_step_bf16_checked",
    "rmsnorm_rows_bf16_checked": "rmsnorm_rows_bf16_checked",
    "adaptive_rmsnorm_rows_bf16_checked": "adaptive_rmsnorm_rows_bf16_checked",
    "add_bf16_checked": "add_bf16_checked",
    "mul_bf16_checked": "mul_bf16_checked",
    "scale_bf16_checked": "scale_bf16_checked",
    "relu2_bf16_checked": "relu2_bf16_checked",
    "scale_rows_bf16_checked": "scale_rows_bf16_checked",
    "bias_rows_bf16_checked": "bias_rows_bf16_checked",
    "broadcast_add_rows_bf16_checked": "broadcast_add_rows_bf16_checked",
    "indexed_affine_bf16_checked": "indexed_affine_bf16_checked",
    "indexed_residual_bf16_checked": "indexed_residual_bf16_checked",
    "widen_bf16_checked": "widen_bf16_checked",
    "row_prefix_f32_checked": "row_prefix_f32_checked",
    "standardize_vector_f32_checked": "standardize_vector_f32_checked",
    "slice_bf16_checked": "slice_bf16_checked",
    "prepend_weight_row_bf16_checked": "prepend_weight_row_bf16_checked",
    "routed_geglu_bf16_checked": "routed_geglu_bf16_checked",
    "routed_swiglu_fp32_route_sum_bf16_checked": "routed_swiglu_fp32_route_sum_bf16_checked",
    "full_softmax_topk_unrenormalized_f32_checked": "full_softmax_topk_unrenormalized_f32_checked",
    "geglu_tanh_bf16_checked": "geglu_tanh_bf16_checked",
    "concat_features_bf16_checked": "concat_features_bf16_checked",
    "argmax_values_bf16_checked": "argmax_values_bf16_checked",
    "sigmoid_mul_bf16_checked": "sigmoid_mul_bf16_checked",
    "rope_interleaved_partial_bf16_checked": "rope_interleaved_partial_bf16_checked",
    "swiglu_bf16_checked": "swiglu_bf16_checked",
    "rope_split_positions_bf16_checked": "rope_split_positions_bf16_checked",
    "rope_split_tables_bf16_checked": "rope_split_tables_bf16_checked",
    "rope_split_interleaved_3d_bf16_checked": "rope_split_interleaved_3d_bf16_checked",
    "rope_split_interleaved_3d_fp32_pos_bf16_checked": "rope_split_interleaved_3d_fp32_pos_bf16_checked",
    "attention_ranges_checked": "attention_ranges_checked",
    "attention_packed_tree64": "attention_ranges_checked",
    "attention_packed_scalar_fp64": "attention_ranges_checked",
    "attention_ranges_bf16_output_only": "attention_ranges_checked",
    "attention_pair_value": "attention_ranges_checked",
    "attention_ordered_value": "attention_ranges_checked",
    "attention_relative_ranges_checked": "attention_relative_ranges_checked",
    "indexed_scale_checked": "indexed_scale_checked",
    "cast_f32_bf16_checked": "cast_f32_bf16_checked",
    "cast_bf16_f32_checked": "cast_bf16_f32_checked",
    "diffusion_flow_unipc_step_f32": "diffusion_flow_unipc_step_f32",
    "diffusion_vp_ddpm_step_checked": "diffusion_vp_ddpm_step_checked",
    "diffusion_vp_ddim_step_checked": "diffusion_vp_ddim_step_checked",
    "diffusion_vp_condition_inputs_checked": "diffusion_vp_condition_inputs_checked",
    "diffusion_embedding_posterior_checked": "diffusion_embedding_posterior_checked",
    "diffusion_guidance_bf16_f32_checked": "diffusion_guidance_bf16_f32_checked",
    "diffusion_guidance_f32_checked": "diffusion_guidance_f32_checked",
    "diffusion_guidance_checked": "diffusion_guidance_checked",
    "diffusion_unit_guidance_checked": "diffusion_unit_guidance_checked",
    "narrow_f32_bf16_checked": "narrow_f32_bf16_checked",
    "equal_i32_scalar_checked": "equal_i32_scalar_checked",
    "audio_duration_logits_to_frames": "audio_duration_logits_to_frames",
    "runtime_extent_sum": "runtime_extent_sum",
    "runtime_extent_scale": "runtime_extent_scale",
    "runtime_extent_affine": "runtime_extent_affine",
    "decoder_features_sequence": "decoder_features_sequence",
    "audio_duration_expand": "audio_duration_expand",
    "runtime_copy_valid": "runtime_copy_valid",
    "audio_istft_mag_phase": "audio_istft_mag_phase",
    "audio_spectral_head_mag_phase": "audio_spectral_head_mag_phase",
    "audio_harmonic_source_checked": "audio_harmonic_source_checked",
    "alignment_attention_dtw": "alignment_attention_dtw",
    "attention_last_query_prob_trace": "attention_last_query_prob_trace",
    "audio_stft_mag_phase_checked": "audio_stft_mag_phase_checked",
    "audio_kaldi_fbank_checked": "audio_kaldi_fbank_checked",
    "audio_raw_log_mel_checked": "audio_raw_log_mel_checked",
    # Header ops
    "audio_wav_decode": "audio_wav_decode",
    "audio_pcm_decode": "audio_pcm_decode",
    "audio_resample": "audio_resample",
    "audio_pad_or_truncate": "audio_pad_or_truncate",
    "audio_hann_window": "audio_hann_window",
    "audio_torch_cpu_randn": "audio_torch_cpu_randn",
    "audio_dither": "audio_dither",
    "audio_preemphasis": "audio_preemphasis",
    "audio_stft_tables": "audio_stft_tables",
    "audio_stft": "audio_stft",
    "audio_mel_filters": "audio_mel_filters",
    "audio_log_mel": "audio_log_mel",
    "audio_feature_normalize": "audio_feature_normalize",
    "audio_fastconformer_subsampling": "audio_fastconformer_subsampling",
    "audio_relative_position": "audio_relative_position",
    "audio_fastconformer_block": "audio_fastconformer_block",
    "audio_encoder_projection": "gemm",
    "audio_tdt_embedding": "embedding",
    "audio_tdt_lstm": "audio_lstm",
    "audio_conv2d": "audio_conv2d",
    "prefix_pad_channel_rows_checked": "layout_transform",
    "channel_time_transpose_checked": "layout_transform",
    "audio_lstm_step_out_of_place": "audio_lstm",
    "audio_tdt_projection": "gemm",
    "audio_tdt_joint_add": "audio_scaled_residual_add",
    "audio_relu": "audio_relu",
    "audio_tdt_relu": "audio_relu",
    "audio_tdt_joint_head": "gemm",
    "audio_tdt_argmax": "audio_argmax",
    "audio_feature_window": "audio_feature_window",
    "audio_conv1d_stem_1": "audio_conv1d",
    "audio_conv1d_stem_2": "audio_conv1d",
    "layout_channel_to_token": "layout_transform",
    "tokenizer": None,  # Metadata op - no kernel (deprecated, use bpe_tokenizer)
    "bpe_tokenizer": None,  # BPE tokenizer - init handled separately
    "wordpiece_tokenizer": None,  # WordPiece tokenizer - init handled separately
    "tiktoken_tokenizer": None,  # TikToken tokenizer - init handled separately
    "patch_embeddings": None,  # Vision model patches - init handled separately
    "patchify": "vision_patchify",
    "patch_projection_image": "patch_projection",
    "patch_proj": "matmul",
    "patch_proj_aux": "matmul",
    "add_stream": "add_stream",
    "position_embeddings": "position_embeddings",
    "vision_position_ids": "position_ids",
    "position_ids_2d": "position_ids",
    "patch_bias_add": "rowwise_bias_add",
    "dense_embedding_lookup": "embedding",  # Token embedding lookup
    "hyper_stream_expand": "hyper_stream_expand",
    "activation_quantize": "quantize",
    "residual_save": "residual_save",
    "embedding": "embedding",

    # Attention block
    "rmsnorm": "rmsnorm",
    "unweighted_rmsnorm": "unweighted_rmsnorm",
    "layernorm": "layernorm",
    "attn_norm": "rmsnorm",
    "block_rmsnorm": "rmsnorm",
    "post_attention_norm": "rmsnorm",
    "ffn_norm": "rmsnorm",
    "post_ffn_norm": "rmsnorm",
    "gemma4_per_layer_prepare": "gemma4_per_layer_prepare",
    "gemma4_per_layer_embed": "gemma4_per_layer_embed",
    "final_logit_softcap": "final_logit_softcap",
    "final_logit_scale": "final_logit_scale",
    "v_norm": "v_norm",
    "qkv_proj": "qkv_projection",  # Or fallback to 3x matmul
    "qkv_packed_proj": "matmul",
    "q_proj": "matmul",
    "cross_q_proj": "matmul",
    "assistant_pre_projection": "matmul",
    "assistant_post_projection": "matmul",
    "assistant_layer_scale": "assistant_layer_scale",
    "q_gate_proj": "matmul",
    "attention_gate_projection": "matmul",
    "k_proj": "matmul",
    "v_proj": "matmul",
    "cross_k_proj": "matmul",
    "cross_v_proj": "matmul",
    "recurrent_qkv_proj": "matmul",
    "recurrent_gate_proj": "matmul",
    "recurrent_alpha_proj": "matmul",
    "recurrent_beta_proj": "matmul",
    "split_q_gate": "split_q_gate",
    "recurrent_split_qkv": "recurrent_split_qkv",
    "split_qkv_packed": "split_qkv_packed_head_major",
    "recurrent_dt_gate": "recurrent_dt_gate",
    "recurrent_conv_state_update": "recurrent_conv_state_update",
    "recurrent_ssm_conv": "ssm_conv1d",
    "recurrent_silu": "recurrent_silu",
    "recurrent_split_conv_qkv": "recurrent_split_conv_qkv",
    "recurrent_qk_l2_norm": "recurrent_qk_l2_norm",
    "recurrent_core": "gated_deltanet",
    "recurrent_norm_gate": "recurrent_norm_gate",
    "attn_gate_sigmoid_mul": "attn_gate_sigmoid_mul",
    "qk_norm_no_weight_scaled": "qk_norm_no_weight_scaled",
    "attn_gate_softplus_mul": "attn_gate_softplus_mul",
    "recurrent_out_proj": "matmul",
    "hyper_mix_attn": "hyper_connection_mix",
    "hyper_inject_attn": "hyper_stream_inject",
    "hyper_mix_mlp": "hyper_connection_mix",
    "hyper_inject_mlp": "hyper_stream_inject",
    "hyper_mix_final": "hyper_connection_final_mix",
    "ple_ngram_embed": "ple_ngram_embed",
    "ple_key_proj": "matmul",
    "ple_value_proj": "matmul",
    "ple_gate_conv_inject": "ple_gate_conv_inject",
    "qsa_index_proj": "matmul",
    "qsa_index_select": "qsa_index_select",
    "qsa_attention": "qsa_attention",
    "mamba_in_proj": "matmul",
    "mamba_in_proj_split": "mamba_in_proj_split",
    "mamba_dt_softplus": "mamba_dt_softplus",
    "mamba_conv1d_silu": "mamba_conv1d_state_update",
    "mamba_selective_scan": "mamba_selective_scan",
    "mamba_rmsnorm_gate": "mamba_rmsnorm_gate",
    "mamba_out_proj": "matmul",
    "rwkv7_time_mix_shifts": "rwkv7_time_mix_shifts",
    "rwkv7_ln0": "layernorm",
    "rwkv7_r_proj": "matmul",
    "rwkv7_k_proj": "matmul",
    "rwkv7_v_proj": "matmul",
    "rwkv7_lora_gates": "rwkv7_lora_gates",
    "rwkv7_vgate_produce": "rwkv7_vgate_produce",
    "rwkv7_vgate_vmix": "rwkv7_vgate_vmix",
    "rwkv7_kk_factor": "rwkv7_kk_factor",
    "rwkv7_norm_kk": "rwkv7_norm_kk",
    "rwkv7_scale_k": "rwkv7_scale_k",
    "rwkv7_wkv_decode": "rwkv7_wkv_decode",
    "rwkv7_out_proj": "matmul",
    "rwkv7_channelmix_decode": "rwkv7_channelmix_decode",
    "rwkv7_trie_tokenizer": None,  # RWKV-7 trie tokenizer - init handled separately
    "moe_router": "matmul",
    "full_softmax_topk_router": "full_softmax_topk_router",
    "routed_softcapped_experts_checked": "routed_softcapped_experts_checked",
    "routed_swiglu_experts_checked": "routed_swiglu_experts_checked",
    "routed_relu2_experts_checked": "routed_relu2_experts_checked",
    "mamba2_step_checked": "mamba2_step_checked",
    "relu2_rows_checked": "relu2_rows_checked",
    "linear_rows_q8_0_checked": "linear_rows_q8_0_checked",
    "linear_rows_iq1_s_checked": "linear_rows_iq1_s_checked",
    "linear_rows_iq1_m_checked": "linear_rows_iq1_m_checked",
    "linear_rows_iq2_xxs_checked": "linear_rows_iq2_xxs_checked",
    "linear_rows_iq2_xs_checked": "linear_rows_iq2_xs_checked",
    "linear_rows_iq2_s_checked": "linear_rows_iq2_s_checked",
    "linear_rows_q2_k_checked": "linear_rows_q2_k_checked",
    "linear_rows_iq3_xxs_checked": "linear_rows_iq3_xxs_checked",
    "linear_rows_iq3_s_checked": "linear_rows_iq3_s_checked",
    "linear_rows_iq4_xs_checked": "linear_rows_iq4_xs_checked",
    "linear_rows_q3_k_checked": "linear_rows_q3_k_checked",
    "linear_rows_q5_1_checked": "linear_rows_q5_1_checked",
    "linear_rows_q5_k_checked": "linear_rows_q5_k_checked",
    "linear_rows_q4_k_checked": "linear_rows_q4_k_checked",
    "linear_rows_q4_k_q8_k_checked": "linear_rows_q4_k_q8_k_checked",
    "linear_rows_q6_k_q8_k_checked": "linear_rows_q6_k_q8_k_checked",
    "linear_rows_q6_k_checked": "linear_rows_q6_k_checked",
    "concat_feature_rows_checked": "concat_feature_rows_checked",
    "rms_pair_concat_rows_checked": "rms_pair_concat_rows_checked",
    "message_control_rows_checked": "message_control_rows_checked",
    "depth_residual_mix_checked": "depth_residual_mix_checked",
    "scaled_head_l2_clip_checked": "scaled_head_l2_clip_checked",
    "sigmoid_gate_rows_checked": "sigmoid_gate_rows_checked",
    "wide_read_rms_checked": "wide_read_rms_checked",
    "wide_write_checked": "wide_write_checked",
    "bf16_matvec_checked": "bf16_matvec_checked",
    "bf16_logits_checked": "bf16_logits_checked",
    "clamped_relu2_checked": "clamped_relu2_checked",
    "causal_silu_step_checked": "causal_silu_step_checked",
    "multi_delta_step_checked": "multi_delta_step_checked",
    "causal_mqa_step_checked": "causal_mqa_step_checked",
    "bf16_affine_checked": "bf16_affine_checked",
    "yarn_qkv_checked": "yarn_qkv_checked",
    "sink_gqa_step_checked": "sink_gqa_step_checked",
    "selected_softmax_checked": "selected_softmax_checked",
    "routed_mxfp4_swiglu_checked": "routed_mxfp4_swiglu_checked",
    "rms_then_scale_checked": "rms_then_scale_checked",
    "gated_fir_checked": "gated_fir_checked",
    "bf16_swiglu_checked": "bf16_swiglu_checked",
    "split_rope_pack_checked": "split_rope_pack_checked",
    "plain_gqa_step_checked": "plain_gqa_step_checked",
    "block_e4m3_matvec_checked": "block_e4m3_matvec_checked",
    "channel_delta_step_checked": "channel_delta_step_checked",
    "conv4_silu_step_checked": "conv4_silu_step_checked",
    "mla_interleaved_step_checked": "mla_interleaved_step_checked",
    "rms_prefix_f32_checked": "rms_prefix_f32_checked",
    "weighted_residual_checked": "weighted_residual_checked",
    "rms_prefix_checked": "rms_prefix_checked",
    "full_softmax_topk_checked": "full_softmax_topk_checked",
    "routed_bf16_swiglu_checked": "routed_bf16_swiglu_checked",
    "mla_yarn_step_checked": "mla_yarn_step_checked",
    "partial_interleaved_rope_checked": "partial_interleaved_rope_checked",
    "packed_swiglu_checked": "packed_swiglu_checked",
    "latent_mxfp4_checked": "latent_mxfp4_checked",
    "residual_add_bf16_checked": "residual_add_bf16_checked",
    "rms_bf16_weight_checked": "rms_bf16_weight_checked",
    "bf16_token_lookup_checked": "bf16_token_lookup_checked",
    "pair_concat_checked": "pair_concat_checked",
    "sigmoid_topk_router_checked": "sigmoid_topk_router_checked",
    "sqrtsoftplus_table_router_checked": "sqrtsoftplus_table_router_checked",
    "sqrtsoftplus_topk_router_checked": "sqrtsoftplus_topk_router_checked",
    "group_limited_topk_router": "group_limited_topk_router",
    "moe_relu2_expert_mlp": "moe_relu2_expert_mlp",
    "shared_relu2_expert_mlp": "shared_relu2_expert_mlp",
    "moe_swiglu_expert_mlp": "moe_swiglu_expert_mlp",
    "moe_swiglu_packed_expert_mlp": "moe_swiglu_packed_expert_mlp",
    "shared_swiglu_expert_mlp": "shared_swiglu_expert_mlp",
    "gated_shared_swiglu_expert_mlp": "gated_shared_swiglu_expert_mlp",
    "farskip_routed_shared_combine": "farskip_routed_shared_combine",
    "kv_a_proj": "matmul",
    "kv_a_layernorm": "rmsnorm",
    "kv_lora_decompress": "kv_lora_decompress",
    "partial_rope_concat": "partial_rope_concat",
    "mla_attention": "attention",
    "rope_qk": "rope",
    "mrope_qk": "rope",
    "kv_cache_store": "kv_cache_store",  # Store K,V to KV cache at pos
    "mla_kv_cache_store": "mla_kv_cache_store",  # Circuit-bound MLA KV store
    "mla_kv_cache_batch_store": "mla_kv_cache_batch_store",
    "attn": "attention",
    "cross_attn": "attention",
    "cross_attn_norm": "layernorm",
    "attn_sliding": "attention_sliding",
    "out_proj": "matmul",  # gemv (decode) or gemm (prefill)
    "cross_out_proj": "matmul",

    # Residual
    "residual_add": "residual_add",
    "bias_add": "bias_add",

    # MLP block
    # NOTE: mega_fused_outproj_mlp_prefill expects head-major attention output,
    # which conflicts with the current pipeline where attention is followed by OutProj.
    # Use simple matmul for mlp_gate_up to avoid the mismatch.
    "mlp_gate_up": "matmul",  # gemv (decode) or gemm (prefill) - use unfused MLP
    "mlp_up": "matmul",
    "relu2": "relu2",
    "silu_mul": "swiglu",
    "geglu": "geglu",
    "gelu": "gelu",
    "mlp_down": "matmul",  # gemv (decode) or gemm (prefill)
    "spatial_merge": "spatial_merge",
    "projector_prep": "projector_prep",
    "branch_spatial_merge": "spatial_merge",
    "branch_layernorm": "layernorm",
    "projector_fc1": "matmul",
    "projector_gelu": "gelu",
    "projector_fc2": "matmul",
    "branch_fc1": "matmul",
    "branch_gelu": "gelu",
    "branch_fc2": "matmul",
    "branch_concat": "feature_concat",

    # QK norm (Qwen3-style: per-head RMSNorm on Q and K after projection)
    "qk_norm": "qk_norm",  # Dedicated kernel wrapping rmsnorm_forward twice
    "q_norm": "q_norm",  # Gemma4 assistant q-only RMSNorm before RoPE

    "rope_q": "rope",
    "attn_shared_kv": "attention",
    "attn_sliding_shared_kv": "attention_sliding",
    "kv_cache_store_shared_q": "kv_cache_store",

    # Footer ops
    "final_rmsnorm": "rmsnorm",
    "weight_tying": None,  # Metadata op - no kernel
    "lm_head": None,  # Metadata op - signals separate lm_head weight (not tied)
    "logits": "matmul",  # gemv (decode) or gemm (prefill)
}

# Map IR1 weight keys to kernel input names
# IR1 uses: wq, wk, wv, wo, w1, w2, ln1_gamma, token_emb, etc.
# Kernel maps use: W, x, gamma, weight, etc.
WEIGHT_TO_KERNEL_INPUT = {
    # Matrix weights → W
    "wq": "W", "wk": "W", "wv": "W", "wo": "W",
    "cross_wq": "W", "cross_wk": "W", "cross_wv": "W", "cross_wo": "W",
    "w1": "W", "w2": "W", "w3": "W",
    "attn_qkv": "W", "attn_gate": "W",
    "ssm_alpha": "W", "ssm_beta": "W", "ssm_out": "W",
    "patch_emb": "W", "patch_emb_aux": "W",
    "mm0_w": "W", "mm1_w": "W",
    "assistant_pre_projection": "W", "assistant_post_projection": "W",
    "layer_output_scale": "scale",
    "branch_fc1_w": "W", "branch_fc2_w": "W",
    # Biases → bias (if kernel has it)
    "bq": "bias", "bk": "bias", "bv": "bias", "bo": "bias",
    "cross_bq": "bias", "cross_bk": "bias", "cross_bv": "bias", "cross_bo": "bias",
    "b1": "bias", "b2": "bias",
    "ssm_dt_bias": "bias",
    "patch_bias": "bias", "bqkv": "bias", "mm0_b": "bias", "mm1_b": "bias",
    "branch_fc1_b": "bias", "branch_fc2_b": "bias",
    # Layer norms → gamma/beta
    "ln0_gamma": "gamma", "ln0_beta": "beta",
    "ln1_gamma": "gamma", "ln2_gamma": "gamma",
    "ln1_beta": "beta", "ln2_beta": "beta",
    "cross_ln_gamma": "gamma", "cross_ln_beta": "beta",
    "branch_norm_gamma": "gamma", "branch_norm_beta": "beta",
    "attn_norm": "gamma", "post_attention_norm": "gamma",
    "ffn_norm": "gamma", "post_ffn_norm": "gamma",
    "ssm_norm": "gamma",
    # QK norm weights → q_gamma, k_gamma
    "q_norm": "q_gamma", "k_norm": "k_gamma",
    # Recurrent block special tensors
    "ssm_conv1d": "kernel",
    "ssm_a": "A",
    "attn_hyper_norm": "norm_weight",
    "attn_hyper_mix_down": "mix_down_weight",
    "attn_hyper_mix_up": "mix_up_weight",
    "attn_hyper_inject": "inject_weight",
    "mlp_hyper_norm": "norm_weight",
    "mlp_hyper_mix_down": "mix_down_weight",
    "mlp_hyper_mix_up": "mix_up_weight",
    "mlp_hyper_inject": "inject_weight",
    # RWKV-7 scalar providers use compact weight-port names in their call ABI.
    "attn_mu_r": "mu_r", "attn_mu_w": "mu_w", "attn_mu_k": "mu_k",
    "attn_mu_v": "mu_v", "attn_mu_a": "mu_a", "attn_mu_g": "mu_g",
    "attn_lora_w1": "w1", "attn_lora_w2": "w2", "attn_lora_w0": "w0",
    "attn_lora_a1": "a1", "attn_lora_a2": "a2", "attn_lora_a0": "a0",
    "attn_lora_g1": "g1", "attn_lora_g2": "g2",
    "attn_lora_v1": "v1", "attn_lora_v2": "v2", "attn_lora_v0": "v0",
    "attn_k_k": "k_k", "attn_k_a": "k_a",
    "attn_wkv_rk": "rk",
    "attn_wkv_ln_w": "ln_w", "attn_wkv_ln_b": "ln_b",
    "ffn_mu": "mu", "ffn_Wk": "Wk", "ffn_Wv": "Wv",
    "final_hyper_norm": "norm_weight",
    "final_hyper_mix_down": "mix_down_weight",
    "final_hyper_mix_up": "mix_up_weight",
    "ple_ngram_embedding": "embedding",
    "ple_layer_multipliers": "layer_multipliers",
    "ple_ngram_heads_offsets": "head_offsets",
    "ple_ngram_heads_vocab_sizes": "head_vocab_sizes",
    "ple_key": "W",
    "ple_value": "W",
    "ple_norm_key": "norm_key_weight",
    "ple_norm_query": "norm_query_weight",
    "ple_norm_conv": "norm_conv_weight",
    "ple_conv": "conv_weight",
    "index_qk": "W",
    "index_q_norm": "q_norm_weight",
    "index_k_norm": "k_norm_weight",
    "moe_expert_gate_up": "expert_gate_up",
    # Embeddings
    "token_emb": "weight",
    "pos_emb": "pos_emb",
    "lm_head": "W",
    # Footer
    "final_ln_weight": "gamma", "final_ln_bias": "bias",
}


def _resolve_config_layer_kind(
    config: Dict[str, Any],
    layer_idx: int,
    *,
    kind_key: str = "layer_kinds",
    interval_key: Optional[str] = None,
    periodic_kind: Optional[str] = None,
    default_kind: str = "",
) -> str:
    kinds = config.get(kind_key)
    if isinstance(kinds, list) and 0 <= layer_idx < len(kinds):
        kind = str(kinds[layer_idx] or "").strip().lower()
        if kind:
            return kind

    if not interval_key or not periodic_kind:
        return default_kind

    interval_value = config.get(interval_key)
    try:
        interval = int(interval_value)
    except Exception:
        interval = 0
    if interval > 0 and layer_idx >= 0:
        return periodic_kind if ((layer_idx + 1) % interval == 0) else default_kind
    return default_kind


def _template_graph_slots(op_item: Dict[str, Any], phase: str) -> Dict[str, Any]:
    return resolve_template_graph_slots(op_item, phase)


def _copy_template_runtime_annotations(op_item: Dict[str, Any], arranged: Dict[str, Any]) -> None:
    """Preserve model-neutral checked-length edges declared by a circuit op."""
    for key in ("produces_runtime_lengths", "consumes_runtime_lengths",
                "runtime_scalar_bindings", "returns_status"):
        if key in op_item:
            arranged[key] = copy.deepcopy(op_item[key])


def _canonical_graph_slot_overrides(
    op_type: str,
    io_kind: str,
    overrides: Optional[Dict[str, str]],
) -> Dict[str, str]:
    """Map unambiguous provider port names onto canonical dataflow ports."""
    if not overrides:
        return {}

    canonical = OP_DATAFLOW.get(op_type, {}).get(io_kind, {})
    if not isinstance(canonical, dict) or not canonical:
        return dict(overrides)

    result = {
        name: slot
        for name, slot in overrides.items()
        if name in canonical
    }
    unmatched = [name for name in overrides if name not in canonical]
    remaining = [name for name in canonical if name not in result]

    # Matmul providers conventionally expose A/C while the operation graph uses
    # x/y. A single-port edge is unambiguous and must retain the circuit slot.
    if len(unmatched) == 1 and len(remaining) == 1:
        result[remaining[0]] = overrides[unmatched[0]]
        return result

    if unmatched:
        raise RuntimeError(
            "HARD CIRCUIT DATAFLOW FAULT: graph_slots ports do not match "
            f"canonical {io_kind} for op={op_type!r}: "
            f"unmatched={unmatched!r}, canonical={sorted(canonical)!r}."
        )
    return result


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


PRE_NORM_OP_NAMES = {"rmsnorm", "layernorm", "attn_norm", "cross_attn_norm", "ffn_norm", "post_attention_norm", "block_rmsnorm"}
# Operations whose FP32 result may fan out to one or more quantized
# projections. The selected consumer contracts decide whether a quantizer is
# inserted; listing an anchor here does not force quantization for BF16/FP32
# providers.
ACTIVATION_QUANTIZATION_ANCHOR_OP_NAMES = PRE_NORM_OP_NAMES | {
    "hyper_mix_attn",
}
RESIDUAL_SOURCE_BRANCH_STARTERS = {
    # Attention branches
    "q_proj", "cross_q_proj", "q_gate_proj", "qkv_proj", "qkv_packed_proj",
    "recurrent_qkv_proj", "recurrent_gate_proj",
    "recurrent_alpha_proj", "recurrent_beta_proj", "mamba_in_proj",
    # Feed-forward / routed expert branches
    "mlp_gate_up", "mlp_gate", "mlp_up", "moe_router",
}
PRE_NORM_Q8_DIRECT_CONSUMERS = RESIDUAL_SOURCE_BRANCH_STARTERS


# Weight name patterns for matching IR1 ops to manifest entries
# Maps: kernel weight ref → possible manifest entry patterns
WEIGHT_PATTERNS = {
    # QKV projection weights and biases
    "wq": ["layer.{L}.wq", "layers.{L}.attention.wq", "layer.{L}.attn_q_gate", "layer.{L}.attn_q", "layer.{L}.mla_q_proj"],
    "wk": ["layer.{L}.wk", "layers.{L}.attention.wk", "layer.{L}.attn_k"],
    "wv": ["layer.{L}.wv", "layers.{L}.attention.wv", "layer.{L}.attn_v"],
    "bq": ["layer.{L}.bq", "layers.{L}.attention.bq"],
    "bk": ["layer.{L}.bk", "layers.{L}.attention.bk"],
    "bv": ["layer.{L}.bv", "layers.{L}.attention.bv"],
    "cross_wq": ["layer.{L}.cross_wq"],
    "cross_wk": ["layer.{L}.cross_wk"],
    "cross_wv": ["layer.{L}.cross_wv"],
    "cross_bq": ["layer.{L}.cross_bq"],
    "cross_bk": ["layer.{L}.cross_bk"],
    "cross_bv": ["layer.{L}.cross_bv"],
    "cross_ln_gamma": ["layer.{L}.cross_ln_gamma"],
    "cross_ln_beta": ["layer.{L}.cross_ln_beta"],

    # QK norm weights (per-head RMSNorm gamma for Q and K)
    "q_norm": ["layer.{L}.q_norm", "layers.{L}.attention.q_norm", "layer.{L}.attn_q_norm"],
    "rope_freqs": ["rope_freqs"],
    "k_norm": ["layer.{L}.k_norm", "layers.{L}.attention.k_norm", "layer.{L}.attn_k_norm"],

    # Recurrent hybrid block weights
    "attn_qkv": ["layer.{L}.attn_qkv"],
    "attn_gate": ["layer.{L}.attn_gate"],
    "ssm_alpha": ["layer.{L}.ssm_alpha"],
    "ssm_beta": ["layer.{L}.ssm_beta"],
    "ssm_conv1d": ["layer.{L}.ssm_conv1d"],
    "ssm_dt_bias": ["layer.{L}.ssm_dt_bias"],
    "ssm_a": ["layer.{L}.ssm_a"],
    "ssm_norm": ["layer.{L}.ssm_norm"],
    "ssm_out": ["layer.{L}.ssm_out"],
    "mamba_in_proj": ["layer.{L}.mamba_in_proj"],
    "mamba_conv1d": ["layer.{L}.mamba_conv1d"],
    "mamba_conv1d_bias": ["layer.{L}.mamba_conv1d_bias"],
    "mamba_dt_bias": ["layer.{L}.mamba_dt_bias"],
    "mamba_a": ["layer.{L}.mamba_a"],
    "mamba_d": ["layer.{L}.mamba_d"],
    "mamba_norm": ["layer.{L}.mamba_norm"],
    "mamba_out_proj": ["layer.{L}.mamba_out_proj"],
    "mla_kv_a_proj": ["layer.{L}.mla_kv_a_proj"],
    "mla_kv_a_norm": ["layer.{L}.mla_kv_a_norm"],
    "mla_kv_b_proj": ["layer.{L}.mla_kv_b_proj"],
    "mla_gate_proj": ["layer.{L}.mla_gate_proj"],
    "moe_router": ["layer.{L}.moe_router"],
    "moe_router_bias": ["layer.{L}.moe_router_bias"],
    "moe_expert_gate": ["layer.{L}.moe_expert_gate", "layer.{L}.moe_expert.{E}.gate"],
    "moe_expert_gate_scale": ["layer.{L}.moe_expert_gate_scale"],
    "moe_expert_up": ["layer.{L}.moe_expert_up", "layer.{L}.moe_expert.{E}.up"],
    "moe_expert_up_scale": ["layer.{L}.moe_expert_up_scale"],
    "moe_expert_down": ["layer.{L}.moe_expert_down", "layer.{L}.moe_expert.{E}.down"],
    "moe_expert_gate_up": ["layer.{L}.moe_expert_gate_up"],
    "moe_expert_down_scale": ["layer.{L}.moe_expert_down_scale"],
    "moe_shared_gate": ["layer.{L}.moe_shared_gate"],
    "moe_shared_gate_scale": ["layer.{L}.moe_shared_gate_scale"],
    "moe_shared_up": ["layer.{L}.moe_shared_up"],
    "moe_shared_up_scale": ["layer.{L}.moe_shared_up_scale"],
    "moe_shared_down": ["layer.{L}.moe_shared_down"],
    "moe_shared_down_scale": ["layer.{L}.moe_shared_down_scale"],
    "moe_shared_router": ["layer.{L}.moe_shared_router"],

    # Output projection
    "wo": ["layer.{L}.wo", "layers.{L}.attention.wo", "layer.{L}.attn_output", "layer.{L}.attn_o", "layer.{L}.mla_out_proj"],
    "bo": ["layer.{L}.bo", "layers.{L}.attention.bo"],
    "cross_wo": ["layer.{L}.cross_wo"],
    "cross_bo": ["layer.{L}.cross_bo"],

    # MLP weights and biases
    "w1": ["layer.{L}.w1", "layers.{L}.feed_forward.w1", "layer.{L}.ffn_gate", "layer.{L}.mlp_gate"],
    "w2": ["layer.{L}.w2", "layers.{L}.feed_forward.w2", "layer.{L}.ffn_down", "layer.{L}.mlp_down"],
    "w3": ["layer.{L}.w3", "layers.{L}.feed_forward.w3", "layer.{L}.ffn_up", "layer.{L}.mlp_up"],
    "b1": ["layer.{L}.b1", "layers.{L}.feed_forward.b1", "v.blk.{L}.ffn_up.bias"],
    "b2": ["layer.{L}.b2", "layers.{L}.feed_forward.b2", "v.blk.{L}.ffn_down.bias"],

    # Layer norms
    "post_attention_norm": ["layer.{L}.post_attention_norm", "layers.{L}.post_attention_norm.weight"],
    "post_ffn_norm": ["layer.{L}.post_ffn_norm", "layer.{L}.post_ffw_norm", "layers.{L}.post_ffn_norm.weight"],
    "per_layer_token_emb": ["per_layer_token_emb"],
    "per_layer_model_proj": ["per_layer_model_proj"],
    "per_layer_proj_norm": ["per_layer_proj_norm"],
    "per_layer_inp_gate": ["layer.{L}.per_layer_inp_gate"],
    "per_layer_proj": ["layer.{L}.per_layer_proj"],
    "per_layer_post_norm": ["layer.{L}.per_layer_post_norm"],
    "layer_output_scale": ["layer.{L}.layer_output_scale"],
    "patch_emb": [
        "patch_emb.weight",
        "patch_embeddings.weight",
        "vision_model.embeddings.patch_embedding.weight",
        "v.patch_embd.weight",
    ],
    "patch_emb_aux": [
        "patch_embeddings.weight.1",
        "vision_model.embeddings.patch_embedding.weight.1",
        "v.patch_embd.weight.1",
    ],
    "patch_bias": [
        "patch_bias",
        "patch_emb.bias",
        "patch_embeddings.bias",
        "vision_model.embeddings.patch_embedding.bias",
        "v.patch_embd.bias",
    ],

    # Header weights
    "token_emb": ["token_emb", "token_embd.weight", "embed_tokens.weight"],
    "pos_emb": ["pos_emb", "pos_embd.weight", "position_embedding", "v.position_embd.weight"],

    # Vocab/tokenizer data (not model weights, but need to track)
    "vocab_offsets": ["vocab_offsets"],
    "vocab_strings": ["vocab_strings"],
    "vocab_merges": ["vocab_merges"],

    # RWKV-7 manifest aliases. Entry names from the safetensors importer
    # preserve the checkpoint names (rwkv7.blocks.*); the compact names
    # remain as fallbacks for GGUF/older exporters.
    "attn_Wr": ["rwkv7.blocks.{L}.att.receptance.weight", "blocks.{L}.attn.r_proj.weight", "attn_Wr"],
    "attn_Wk": ["rwkv7.blocks.{L}.att.key.weight", "blocks.{L}.attn.k_proj.weight", "attn_Wk"],
    "attn_Wv": ["rwkv7.blocks.{L}.att.value.weight", "blocks.{L}.attn.v_proj.weight", "attn_Wv"],
    "attn_Wo": ["rwkv7.blocks.{L}.att.output.weight", "blocks.{L}.attn.o_proj.weight", "attn_Wo"],
    "attn_mu_r": ["rwkv7.blocks.{L}.att.x_r", "blocks.{L}.attn.mu_r", "attn_mu_r"],
    "attn_mu_w": ["rwkv7.blocks.{L}.att.x_w", "blocks.{L}.attn.mu_w", "attn_mu_w"],
    "attn_mu_k": ["rwkv7.blocks.{L}.att.x_k", "blocks.{L}.attn.mu_k", "attn_mu_k"],
    "attn_mu_v": ["rwkv7.blocks.{L}.att.x_v", "blocks.{L}.attn.mu_v", "attn_mu_v"],
    "attn_mu_a": ["rwkv7.blocks.{L}.att.x_a", "blocks.{L}.attn.mu_a", "attn_mu_a"],
    "attn_mu_g": ["rwkv7.blocks.{L}.att.x_g", "blocks.{L}.attn.mu_g", "attn_mu_g"],
    "attn_lora_w1": ["rwkv7.blocks.{L}.att.w1", "blocks.{L}.attn.lora_w1", "attn_lora_w1"],
    "attn_lora_w2": ["rwkv7.blocks.{L}.att.w2", "blocks.{L}.attn.lora_w2", "attn_lora_w2"],
    "attn_lora_w0": ["rwkv7.blocks.{L}.att.w0", "blocks.{L}.attn.lora_w0", "attn_lora_w0"],
    "attn_lora_a1": ["rwkv7.blocks.{L}.att.a1", "blocks.{L}.attn.lora_a1", "attn_lora_a1"],
    "attn_lora_a2": ["rwkv7.blocks.{L}.att.a2", "blocks.{L}.attn.lora_a2", "attn_lora_a2"],
    "attn_lora_a0": ["rwkv7.blocks.{L}.att.a0", "blocks.{L}.attn.lora_a0", "attn_lora_a0"],
    "attn_lora_g1": ["rwkv7.blocks.{L}.att.g1", "blocks.{L}.attn.lora_g1", "attn_lora_g1"],
    "attn_lora_g2": ["rwkv7.blocks.{L}.att.g2", "blocks.{L}.attn.lora_g2", "attn_lora_g2"],
    "attn_lora_v1": ["rwkv7.blocks.{L}.att.v1", "blocks.{L}.attn.lora_v1", "attn_lora_v1"],
    "attn_lora_v2": ["rwkv7.blocks.{L}.att.v2", "blocks.{L}.attn.lora_v2", "attn_lora_v2"],
    "attn_lora_v0": ["rwkv7.blocks.{L}.att.v0", "blocks.{L}.attn.lora_v0", "attn_lora_v0"],
    "attn_k_k": ["rwkv7.blocks.{L}.att.k_k", "blocks.{L}.attn.k_k", "attn_k_k"],
    "attn_k_a": ["rwkv7.blocks.{L}.att.k_a", "blocks.{L}.attn.k_a", "attn_k_a"],
    "attn_wkv_rk": ["rwkv7.blocks.{L}.att.r_k", "blocks.{L}.attn.wkv_rk", "attn_wkv_rk"],
    "attn_wkv_ln_w": ["rwkv7.blocks.{L}.att.ln_x.weight", "blocks.{L}.attn.wkv_ln_w", "attn_wkv_ln_w"],
    "attn_wkv_ln_b": ["rwkv7.blocks.{L}.att.ln_x.bias", "blocks.{L}.attn.wkv_ln_b", "attn_wkv_ln_b"],
    "ffn_mu": ["rwkv7.blocks.{L}.ffn.x_k", "blocks.{L}.ffn.mu", "ffn_mu"],
    "ffn_Wk": ["rwkv7.blocks.{L}.ffn.key.weight", "blocks.{L}.ffn.Wk.weight", "ffn_Wk"],
    "ffn_Wv": ["rwkv7.blocks.{L}.ffn.value.weight", "blocks.{L}.ffn.Wv.weight", "ffn_Wv"],
    "ln0_gamma": ["rwkv7.blocks.0.ln0.weight", "blocks.0.ln0.weight", "ln0_gamma"],
    "ln0_beta": ["rwkv7.blocks.0.ln0.bias", "blocks.0.ln0.bias", "ln0_beta"],

    # Footer weights
    "lm_head": ["lm_head.weight", "output.weight"],
    "final_ln_weight": ["final_ln_weight", "norm.weight", "v.post_ln.weight", "rwkv7.ln_out.weight"],
    "final_ln_bias": ["final_ln_bias", "norm.bias", "v.post_ln.bias", "rwkv7.ln_out.bias"],
    "output_weight": ["output.weight", "lm_head.weight"],
    "bqkv": ["layer.{L}.attn_qkv.bias", "v.blk.{L}.attn_qkv.bias"],
    "mm0_w": ["mm.0.weight"],
    "mm0_b": ["mm.0.bias"],
    "mm1_w": ["mm.2.weight", "mm.input_projection.weight"],
    "mm1_b": ["mm.2.bias"],
    "assistant_pre_projection": ["assistant.pre_projection"],
    "assistant_post_projection": ["assistant.post_projection"],
    "attn_qkv": ["layer.{L}.attn_qkv", "layer.{L}.attn_qkv.weight", "v.blk.{L}.attn_qkv.weight"],
    "ln1_gamma": ["layer.{L}.ln1_gamma", "layers.{L}.attention_norm.weight", "layer.{L}.attn_norm", "layer.{L}.block_norm", "v.blk.{L}.ln1.weight", "rwkv7.blocks.{L}.ln1.weight"],
    "ln2_gamma": ["layer.{L}.ln2_gamma", "layers.{L}.ffn_norm.weight", "layer.{L}.post_attention_norm", "v.blk.{L}.ln2.weight", "rwkv7.blocks.{L}.ln2.weight"],
    "ln1_beta": ["layer.{L}.ln1_beta", "layers.{L}.attention_norm.bias", "v.blk.{L}.ln1.bias", "rwkv7.blocks.{L}.ln1.bias"],
    "ln2_beta": ["layer.{L}.ln2_beta", "layers.{L}.ffn_norm.bias", "v.blk.{L}.ln2.bias", "rwkv7.blocks.{L}.ln2.bias"],
    "wo": ["layer.{L}.wo", "layers.{L}.attention.wo", "layer.{L}.attn_output", "layer.{L}.attn_o", "layer.{L}.mla_out_proj", "v.blk.{L}.attn_out.weight"],
    "bo": ["layer.{L}.bo", "layers.{L}.attention.bo", "v.blk.{L}.attn_out.bias"],
    "w1": ["layer.{L}.w1", "layers.{L}.feed_forward.w1", "layer.{L}.ffn_gate", "layer.{L}.mlp_gate", "v.blk.{L}.ffn_gate.weight"],
    "w2": ["layer.{L}.w2", "layers.{L}.feed_forward.w2", "layer.{L}.ffn_down", "layer.{L}.mlp_down", "v.blk.{L}.ffn_down.weight"],
    "w3": ["layer.{L}.w3", "layers.{L}.feed_forward.w3", "layer.{L}.ffn_up", "layer.{L}.mlp_up", "v.blk.{L}.ffn_up.weight"],
    "branch_norm_gamma": ["v.deepstack.{L}.norm.weight"],
    "branch_norm_beta": ["v.deepstack.{L}.norm.bias"],
    "branch_fc1_w": ["v.deepstack.{L}.fc1.weight"],
    "branch_fc1_b": ["v.deepstack.{L}.fc1.bias"],
    "branch_fc2_w": ["v.deepstack.{L}.fc2.weight"],
    "branch_fc2_b": ["v.deepstack.{L}.fc2.bias"],
    "attn_hyper_norm": ["layer.{L}.attn_hyper.norm"],
    "attn_hyper_mix_down": ["layer.{L}.attn_hyper.mix_down"],
    "attn_hyper_mix_up": ["layer.{L}.attn_hyper.mix_up"],
    "attn_hyper_inject": ["layer.{L}.attn_hyper.inject"],
    "mlp_hyper_norm": ["layer.{L}.mlp_hyper.norm"],
    "mlp_hyper_mix_down": ["layer.{L}.mlp_hyper.mix_down"],
    "mlp_hyper_mix_up": ["layer.{L}.mlp_hyper.mix_up"],
    "mlp_hyper_inject": ["layer.{L}.mlp_hyper.inject"],
    "final_hyper_norm": ["hyper.norm"],
    "final_hyper_mix_down": ["hyper.mix_down"],
    "final_hyper_mix_up": ["hyper.mix_up"],
    "ple_ngram_embedding": ["layer.{L}.ple_ngram_embedding"],
    "ple_layer_multipliers": ["layer.{L}.ple_layer_multipliers"],
    "ple_ngram_heads_offsets": ["layer.{L}.ple_ngram_heads_offsets"],
    "ple_ngram_heads_vocab_sizes": ["layer.{L}.ple_ngram_heads_vocab_sizes"],
    "ple_key": ["layer.{L}.ple_key"],
    "ple_value": ["layer.{L}.ple_value"],
    "ple_norm_key": ["layer.{L}.ple_norm_key"],
    "ple_norm_query": ["layer.{L}.ple_norm_query"],
    "ple_norm_conv": ["layer.{L}.ple_norm_conv"],
    "ple_conv": ["layer.{L}.ple_conv"],
    "index_qk": ["layer.{L}.index_qk"],
    "index_q_norm": ["layer.{L}.index_q_norm"],
    "index_k_norm": ["layer.{L}.index_k_norm"],
}

# Template op → weight refs it uses
# This tells us which weights each template op needs
TEMPLATE_OP_WEIGHTS = {
    "feature_concat_broadcast_rows": [],
    "audio_lstm_bidirectional_scan": ["weight_ih", "weight_hh", "bias_ih", "bias_hh"],
    "audio_adaptive_layer_norm": ["projection_weight", "projection_bias"],
    "audio_adain_instance_norm": ["norm_weight", "norm_bias"],
    "audio_scaled_sum_strided_checked": [],
    "audio_concat_channels_checked": [],
    "linear_rows_checked": ["weight", "bias"],
    "embedding_three_table_layer_norm": ["word", "position", "token_type", "gamma", "beta"],
    "audio_duration_logits_to_frames": [],
    "runtime_extent_sum": [],
    "runtime_extent_scale": [],
    "runtime_extent_affine": [],
    "sinusoidal_features_checked": ["frequencies"],
    "sinusoidal_constant_tables_checked": ["positions", "frequencies"],
    "rope_pairwise_rows_checked": [],
    "audio_noise_counter_gaussian": [],
    "audio_spectrum_cartesian_checked": [],
    "audio_istft_complex_window_checked": [],
    "audio_upsample_linear_checked": [],
    "decoder_features_sequence": [],
    "audio_upsample_nearest_checked": [],
    "audio_conv_transpose1d_depthwise_checked": ["weight", "bias"],
    "audio_conv_transpose1d_dense_checked": ["weight", "bias"],
    "audio_conv_transpose1d_dense_crop_right_checked": ["weight", "bias"],
    "audio_reflect_pad1d_left_checked": [],
    "audio_zero_pad1d_left_checked": [],
    "audio_duration_expand": [],
    "runtime_copy_valid": [],
    "audio_istft_mag_phase": [],
    "audio_spectral_head_mag_phase": [],
    "audio_harmonic_source_checked": [],
    "alignment_attention_dtw": [],
    "attention_last_query_prob_trace": [],
    "audio_stft_mag_phase_checked": [],
    "clip_strided_checked": [],
    "tanh_strided_checked": [],
    "audio_snake_strided_checked": ["alpha"],
    "audio_snake_beta_strided_checked": ["alpha", "beta"],
    # Header (tokenizer is metadata, not model weights)
    "audio_wav_decode": [],
    "audio_pcm_decode": [],
    "audio_resample": [],
    "audio_pad_or_truncate": [],
    "audio_hann_window": [],
    "audio_torch_cpu_randn": [],
    "audio_dither": [],
    "audio_preemphasis": [],
    "audio_stft_tables": [],
    "audio_stft": [],
    "audio_mel_filters": [],
    "audio_log_mel": [],
    "audio_feature_normalize": [],
    "audio_fastconformer_subsampling": [
        "conv0_weight", "conv0_bias",
        "depthwise1_weight", "depthwise1_bias",
        "pointwise1_weight", "pointwise1_bias",
        "depthwise2_weight", "depthwise2_bias",
        "pointwise2_weight", "pointwise2_bias",
        "linear_weight", "linear_bias",
    ],
    "audio_relative_position": [],
    "audio_fastconformer_block": [
        "ff1_norm_weight", "ff1_norm_bias", "ff1_up_weight", "ff1_up_bias",
        "ff1_down_weight", "ff1_down_bias", "attn_norm_weight", "attn_norm_bias",
        "q_weight", "q_bias", "k_weight", "k_bias", "v_weight", "v_bias",
        "relative_weight", "attn_bias_u", "attn_bias_v", "attn_out_weight",
        "attn_out_bias", "conv_norm_weight", "conv_norm_bias", "conv_pw1_weight",
        "conv_pw1_bias", "conv_dw_weight", "conv_dw_bias", "conv_bn_mean",
        "conv_bn_variance", "conv_bn_weight", "conv_bn_bias", "conv_pw2_weight",
        "conv_pw2_bias", "ff2_norm_weight", "ff2_norm_bias", "ff2_up_weight",
        "ff2_up_bias", "ff2_down_weight", "ff2_down_bias", "out_norm_weight",
        "out_norm_bias",
    ],
    "audio_encoder_projection": ["weight", "bias"],
    "audio_tdt_embedding": ["token_emb"],
    "audio_tdt_lstm": ["weight_ih", "weight_hh", "bias_ih", "bias_hh"],
    "audio_tdt_projection": ["weight", "bias"],
    "audio_tdt_joint_add": [],
    "audio_relu": [],
    "audio_tdt_relu": [],
    "audio_tdt_joint_head": ["weight", "bias"],
    "audio_tdt_argmax": [],
    "audio_feature_window": [],
    "audio_conv1d_stem_1": ["audio_conv1_weight", "audio_conv1_bias"],
    "audio_conv1d_stem_2": ["audio_conv2_weight", "audio_conv2_bias"],
    "layout_channel_to_token": [],
    "tokenizer": [],  # Deprecated, use bpe_tokenizer
    "bpe_tokenizer": [],  # BPE tokenizer data handled separately (not model weights)
    "wordpiece_tokenizer": [],  # WordPiece tokenizer data handled separately
    "patch_embeddings": [],  # Vision model patches handled separately
    "patchify": [],
    "patch_projection_image": ["patch_emb", "patch_emb_aux", "patch_bias"],
    "patch_proj": ["patch_emb", "patch_bias"],
    "patch_proj_aux": ["patch_emb_aux"],
    "patch_bias_add": ["patch_bias"],
    "position_embeddings": ["pos_emb"],
    "vision_position_ids": [],
    "position_ids_2d": [],
    "dense_embedding_lookup": ["token_emb"],  # Token embeddings only (pos_emb for non-RoPE)
    "hyper_stream_expand": [],
    "activation_quantize": [],
    "assistant_pre_projection": ["assistant_pre_projection"],

    # Attention block (body + footer)
    # Body: uses ln1_gamma, ln2_gamma (per-layer)
    # Footer: uses final_ln_weight, final_ln_bias (once)
    "rmsnorm": ["ln1_gamma", "ln2_gamma", "final_ln_weight", "final_ln_bias"],
    "layernorm": ["ln1_gamma", "ln1_beta", "ln2_gamma", "ln2_beta", "final_ln_weight", "final_ln_bias"],
    "cross_attn_norm": ["cross_ln_gamma", "cross_ln_beta"],
    "attn_norm": ["ln1_gamma"],
    "block_rmsnorm": ["ln1_gamma", "post_attention_norm"],
    "post_attention_norm": ["post_attention_norm"],
    "ffn_norm": ["ln2_gamma"],
    "post_ffn_norm": ["post_ffn_norm"],
    "gemma4_per_layer_prepare": [
        "per_layer_token_emb",
        "per_layer_model_proj",
        "per_layer_proj_norm",
    ],
    "gemma4_per_layer_embed": [
        "per_layer_inp_gate",
        "per_layer_proj",
        "per_layer_post_norm",
        "layer_output_scale",
    ],
    "assistant_layer_scale": ["layer_output_scale"],
    "final_logit_softcap": [],
    "final_logit_scale": [],
    "v_norm": [],
    "unweighted_rmsnorm": [],
    "qk_norm_no_weight_scaled": [],
    "final_rmsnorm": ["final_ln_weight", "final_ln_bias"],
    "qkv_proj": ["wq", "wk", "wv", "bq", "bk", "bv"],  # QKV + optional biases (for fused kernel)
    "qkv_packed_proj": ["attn_qkv", "bqkv"],
    "q_proj": ["wq", "bq", "wq_input_min", "wq_input_max", "wq_output_min", "wq_output_max"],  # Q projection only (when split)
    "cross_q_proj": ["cross_wq", "cross_bq"],
    "q_gate_proj": ["wq", "bq"],  # Joint Q + gate projection
    "attention_gate_projection": ["mla_gate_proj"],
    "k_proj": ["wk", "bk", "wk_input_min", "wk_input_max", "wk_output_min", "wk_output_max"],  # K projection only (when split)
    "v_proj": ["wv", "bv", "wv_input_min", "wv_input_max", "wv_output_min", "wv_output_max"],  # V projection only (when split)
    "cross_k_proj": ["cross_wk", "cross_bk"],
    "cross_v_proj": ["cross_wv", "cross_bv"],
    "split_q_gate": [],
    "recurrent_packed_proj": ["attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta"],
    "recurrent_qkv_proj": ["attn_qkv"],
    "recurrent_gate_proj": ["attn_gate"],
    "recurrent_alpha_proj": ["ssm_alpha"],
    "recurrent_beta_proj": ["ssm_beta"],
    "recurrent_split_qkv": [],
    "split_qkv_packed": [],
    "recurrent_dt_gate": ["ssm_dt_bias", "ssm_a"],
    "recurrent_conv_state_update": [],
    "recurrent_ssm_conv": ["ssm_conv1d"],
    "recurrent_silu": [],
    "recurrent_split_conv_qkv": [],
    "recurrent_qk_l2_norm": [],
    "recurrent_core": [],
    "recurrent_norm_gate": ["ssm_norm"],
    "recurrent_out_proj": ["ssm_out"],
    "hyper_mix_attn": ["attn_hyper_norm", "attn_hyper_mix_down", "attn_hyper_mix_up", "attn_hyper_inject"],
    "hyper_inject_attn": [],
    "hyper_mix_mlp": ["mlp_hyper_norm", "mlp_hyper_mix_down", "mlp_hyper_mix_up", "mlp_hyper_inject"],
    "hyper_inject_mlp": [],
    "hyper_mix_final": ["final_hyper_norm", "final_hyper_mix_down", "final_hyper_mix_up"],
    "ple_ngram_embed": ["ple_ngram_embedding", "ple_layer_multipliers", "ple_ngram_heads_offsets", "ple_ngram_heads_vocab_sizes"],
    "ple_key_proj": ["ple_key"],
    "ple_value_proj": ["ple_value"],
    "ple_gate_conv_inject": ["ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv"],
    "qsa_index_proj": ["index_qk"],
    "qsa_index_select": ["index_q_norm", "index_k_norm"],
    "qsa_attention": [],
    "mamba_in_proj": ["mamba_in_proj"],
    "mamba_in_proj_split": [],
    "mamba_dt_softplus": ["mamba_dt_bias"],
    "mamba_conv1d_silu": ["mamba_conv1d", "mamba_conv1d_bias"],
    "mamba_selective_scan": ["mamba_a", "mamba_d"],
    "mamba_rmsnorm_gate": ["mamba_norm"],
    "mamba_out_proj": ["mamba_out_proj"],
    "moe_router": ["moe_router"],
    "group_limited_topk_router": ["moe_router_bias"],
    "moe_relu2_expert_mlp": ["moe_expert_up", "moe_expert_down"],
    "shared_relu2_expert_mlp": ["moe_shared_up", "moe_shared_down"],
    "moe_swiglu_expert_mlp": ["moe_expert_gate", "moe_expert_gate_scale", "moe_expert_up", "moe_expert_up_scale", "moe_expert_down", "moe_expert_down_scale"],
    "moe_swiglu_packed_expert_mlp": ["moe_expert_gate_up", "moe_expert_down"],
    "shared_swiglu_expert_mlp": ["moe_shared_gate", "moe_shared_gate_scale", "moe_shared_up", "moe_shared_up_scale", "moe_shared_down", "moe_shared_down_scale"],
    "gated_shared_swiglu_expert_mlp": ["moe_shared_gate", "moe_shared_up", "moe_shared_down", "moe_shared_router"],
    "farskip_routed_shared_combine": ["moe_shared_gate", "moe_shared_up", "moe_shared_down"],
    "kv_a_proj": ["mla_kv_a_proj"],
    "kv_a_layernorm": ["mla_kv_a_norm"],
    "kv_lora_decompress": ["mla_kv_b_proj"],
    "partial_rope_concat": [],
    "mla_attention": [],
    "qk_norm": ["q_norm", "k_norm"],  # Per-head RMSNorm gamma weights for Q and K
    "q_norm": ["q_norm"],  # Per-head RMSNorm gamma weights for Q-only shared-KV attention
    "rope_qk": [],  # No model weights (uses precomputed tables)
    "rope_q": [],  # No model weights (uses direct RoPE params/frequency factors)
    "mrope_qk": [],  # No model weights (runtime positions + RoPE params)
    "attn": [],  # No model weights
    "cross_attn": [],
    "attn_sliding": [],  # No model weights (kernel op handles windowing)
    "attn_shared_kv": [],  # No model weights; q_scratch is used as Q/K/V
    "attn_sliding_shared_kv": [],  # No model weights; q_scratch is used as Q/K/V with SWA
    "mla_kv_cache_batch_store": [],
    "mla_kv_cache_store": [],
    "kv_cache_store_shared_q": [],  # No model weights; writes q_scratch to K/V cache
    "attn_gate_sigmoid_mul": [],  # No model weights
    "attn_gate_softplus_mul": [],  # No model weights
    "out_proj": ["wo", "bo", "wo_input_min", "wo_input_max", "wo_output_min", "wo_output_max"],  # Output projection + optional bias
    "rwkv7_r_proj": ["attn_Wr"],
    "rwkv7_k_proj": ["attn_Wk"],
    "rwkv7_v_proj": ["attn_Wv"],
    "rwkv7_out_proj": ["attn_Wo"],
    "rwkv7_ln0": ["ln0_gamma", "ln0_beta"],
    "rwkv7_time_mix_shifts": ["attn_mu_r", "attn_mu_w", "attn_mu_k", "attn_mu_v", "attn_mu_a", "attn_mu_g"],
    "rwkv7_lora_gates": ["attn_lora_w1", "attn_lora_w2", "attn_lora_w0", "attn_lora_a1", "attn_lora_a2", "attn_lora_a0", "attn_lora_g1", "attn_lora_g2"],
    "rwkv7_vgate_produce": [],
    "rwkv7_vgate_vmix": ["attn_lora_v1", "attn_lora_v2", "attn_lora_v0"],
    "rwkv7_kk_factor": ["attn_k_k"],
    "rwkv7_norm_kk": [],
    "rwkv7_scale_k": ["attn_k_a"],
    "rwkv7_wkv_decode": ["attn_wkv_rk", "attn_wkv_ln_w", "attn_wkv_ln_b"],
    "rwkv7_channelmix_decode": ["ffn_mu", "ffn_Wk", "ffn_Wv"],
    "cross_out_proj": ["cross_wo", "cross_bo"],
    "residual_add": [],  # No model weights
    "add_stream": [],

    # MLP block
    "mlp_gate_up": ["w1", "w3", "b1", "w1_input_min", "w1_input_max", "w1_output_min", "w1_output_max", "w3_input_min", "w3_input_max", "w3_output_min", "w3_output_max"],  # Gate + up projection
    "mlp_up": ["w3", "b1"],  # Plain up projection
    "silu_mul": [],  # No model weights
    "geglu": [],  # No model weights
    "gelu": [],  # No model weights
    "mlp_down": ["w2", "b2", "w2_input_min", "w2_input_max", "w2_output_min", "w2_output_max"],  # Down projection
    "spatial_merge": [],
    "projector_prep": [],
    "branch_spatial_merge": [],
    "branch_layernorm": ["branch_norm_gamma", "branch_norm_beta"],
    "projector_fc1": ["mm0_w", "mm0_b"],
    "projector_gelu": [],
    "projector_fc2": ["mm1_w", "mm1_b", "mm1_w_input_min", "mm1_w_input_max", "mm1_w_output_min", "mm1_w_output_max"],
    "branch_fc1": ["branch_fc1_w", "branch_fc1_b"],
    "branch_gelu": [],
    "branch_fc2": ["branch_fc2_w", "branch_fc2_b"],
    "branch_concat": [],

    # Footer
    "weight_tying": [],  # Metadata only
    "assistant_post_projection": ["assistant_post_projection"],
    # logits source is resolved at runtime contract time:
    # - tied -> token_emb
    # - untied -> lm_head/output.weight
    "logits": ["lm_head"],
}
