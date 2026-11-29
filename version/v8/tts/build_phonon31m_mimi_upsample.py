"""Declare the Mimi streaming rate conversion with an explicit history row."""

from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(frames, *, channels=512, stride=16):
    """Consume [previous frame, new frames] in channel-major order."""
    if any(type(n) is not int or not 1 <= n <= cap
           for n, cap in ((frames, 2048), (channels, 1024), (stride, 64))):
        raise ValueError("unsupported streaming convolution geometry")
    padded = frames + 1
    emitted = frames * stride
    kernel_width = 2 * stride
    count = channels * emitted
    graph = projection_graph(frames, channels, channels)
    graph["name"] = "phonon31m_mimi_upsample"
    graph["native_entry"]["function"] = "ck_phonon31m_mimi_upsample"
    graph["activation_buffers"] = {
        "chunk_with_history": {"shape": [channels, padded]},
        "upsampled": {"shape": [channels, emitted]},
    }
    graph["activation_bindings"] = {name: name for name in graph["activation_buffers"]}
    graph["block_types"]["block"]["body"]["ops"] = [{
        "id": "upsample", "op": "audio_conv_transpose1d_depthwise_checked",
        "kernel": "audio_conv_transpose1d_depthwise_channel_major_f32_checked",
        "returns_status": True,
        "weight_refs": {"weight": "upsample.weight", "bias": "upsample.zero_bias"},
        "graph_slots": {"inputs": {"input": "external:chunk_with_history"}, "outputs": {"output": "upsampled"}},
        "params": {"C": channels, "T": padded, "K": kernel_width, "U": emitted, "Q": count,
                   "call_constants": {
                       "deconv_input_elements": channels * padded, "deconv_input_stride": padded,
                       "deconv_weight_elements": channels * kernel_width, "deconv_bias_elements": channels,
                       "deconv_output_elements": count, "deconv_output_stride": emitted,
                       "deconv_scratch_elements": count, "deconv_channels": channels,
                       "deconv_input_frames": padded, "deconv_kernel_size": kernel_width,
                       "deconv_stride": stride, "deconv_padding": stride,
                       "deconv_output_padding": 0, "deconv_output_frames": emitted,
                   }},
    }]
    config = {
        "num_layers": 1, "embed_dim": channels, "num_heads": 1,
        "num_kv_heads": 1, "head_dim": channels, "intermediate_size": channels,
        "context_length": frames, "max_seq_len": frames,
    }
    return graph, config, {
        "upsample.weight": ([channels, 1, kernel_width], "F32"),
        "upsample.zero_bias": ([channels], "F32"),
    }
