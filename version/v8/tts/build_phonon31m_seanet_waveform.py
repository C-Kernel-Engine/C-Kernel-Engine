"""Compose Phonon latent-to-waveform on a fresh Mimi decoder state."""

from math import prod

from version.v8.tts.build_phonon31m_codec_ingress import build_circuit as ingress_circuit
from version.v8.tts.build_phonon31m_mimi_transformer import build_connected


def transpose(name, source, rows, columns):
    return {
        "id": name, "op": "transpose_strided_checked", "kernel": "transpose_strided_f32_checked",
        "returns_status": True, "graph_slots": {"inputs": {"input": source}, "outputs": {"output": name}},
        "params": {"R": rows, "C": columns, "call_constants": {
            "transpose_input_elements": rows * columns, "transpose_input_stride": columns,
            "transpose_output_elements": rows * columns, "transpose_output_stride": rows,
            "transpose_rows": rows, "transpose_columns": columns,
        }},
    }


def zero_pad(name, source, channels, frames, left):
    padded = frames + left
    return {
        "id": name, "op": "audio_zero_pad1d_left_checked",
        "kernel": "audio_zero_pad1d_left_channel_major_f32_checked", "returns_status": True,
        "graph_slots": {"inputs": {"input": source}, "outputs": {"output": name}},
        "params": {"C": channels, "T": frames, "U": padded, "call_constants": {
            "zero_pad_input_elements": channels * frames, "zero_pad_input_stride": frames,
            "zero_pad_output_elements": channels * padded, "zero_pad_output_stride": padded,
            "zero_pad_channels": channels, "zero_pad_input_frames": frames,
            "zero_pad_left_padding": left, "zero_pad_output_frames": padded,
        }},
    }


def build_circuit(frames, *, width=512, heads=8, inner=2048, filters=64, rates=(6, 5, 4), stride=16, avx2_conv=False):
    """Decode a bounded projected feature chunk with a fresh transformer and SEANet."""
    if type(filters) is not int or filters < 2 or filters % 2 or not rates or any(
        type(rate) is not int or rate < 1 for rate in rates
    ):
        raise ValueError("invalid SEANet geometry")
    graph, config, weights = build_connected(frames, width=width, heads=heads, inner=inner, stride=stride)
    graph["name"] = "phonon31m_mimi_seanet_waveform"
    graph["native_entry"]["function"] = "ck_phonon_mimi_seanet_waveform"
    ops = graph["block_types"]["block"]["body"]["ops"]
    length = frames * stride
    channels = filters * 2 ** len(rates)

    def buffer(name, count, rows):
        graph["activation_buffers"][name] = {"shape": [count, rows]}
        graph["activation_bindings"][name] = name

    def append(name, count, rows, kind, kernel, inputs, dims, args, refs=None):
        buffer(name, count, rows)
        op = {"id": name, "op": kind, "kernel": kernel, "returns_status": True,
              "graph_slots": {"inputs": inputs, "outputs": {"output": name}},
              "params": {**dims, "call_constants": args}}
        if refs:
            op["weight_refs"] = refs
        ops.append(op)
        return name

    def declare(stem, shape, out_channels):
        weights[stem + ".weight"] = (shape, "F32")
        weights[stem + ".bias"] = ([out_channels], "F32")
        return {"weight": stem + ".weight", "bias": stem + ".bias"}

    conv_provider = ("audio_conv1d_checked_channel_major_f32_avx2_fma" if avx2_conv
                     else "audio_conv1d_checked_channel_major_f32")

    def conv(name, source, inputs, outputs, rows, taps, stem):
        padded = rows + taps - 1
        if taps > 1:
            pad = name + "_pad"
            buffer(pad, inputs, padded)
            ops.append(zero_pad(pad, source, inputs, rows, taps - 1))
            source = pad
        count = outputs * rows
        return append(name, outputs, rows, "audio_conv1d_checked",
            conv_provider, {"input": source},
            {"I": inputs, "O": outputs, "T": padded, "K": taps, "U": rows, "Q": count}, {
                "conv_input_elements": inputs * padded, "conv_input_stride": padded,
                "conv_weight_elements": inputs * outputs * taps, "conv_bias_elements": outputs,
                "conv_output_elements": count, "conv_output_stride": rows, "conv_scratch_elements": count,
                "conv_input_channels": inputs, "conv_output_channels": outputs,
                "conv_input_frames": padded, "conv_kernel_size": taps, "conv_stride": 1,
                "conv_padding": 0, "conv_output_frames": rows,
            }, declare(stem, [outputs, inputs, taps], outputs))

    def elu(name, source, count, rows):
        return append(name, count, rows, "elu_strided_checked", "elu_strided_f32_checked",
            {"input": source}, {"R": count, "C": rows}, {
                "elu_input_elements": count * rows, "elu_input_stride": rows,
                "elu_output_elements": count * rows, "elu_output_stride": rows,
                "elu_rows": count, "elu_columns": rows,
            })

    def upsample(name, source, inputs, outputs, rows, rate, stem):
        taps, emitted = 2 * rate, rows * rate
        count = outputs * emitted
        return append(name, outputs, emitted, "audio_conv_transpose1d_dense_crop_right_checked",
            "audio_conv_transpose1d_dense_crop_right_channel_major_f32_checked", {"input": source},
            {"I": inputs, "O": outputs, "T": rows, "K": taps, "U": emitted, "Q": count}, {
                "cropped_deconv_input_elements": inputs * rows, "cropped_deconv_input_stride": rows,
                "cropped_deconv_weight_elements": inputs * outputs * taps,
                "cropped_deconv_bias_elements": outputs, "cropped_deconv_output_elements": count,
                "cropped_deconv_output_stride": emitted, "cropped_deconv_scratch_elements": count,
                "cropped_deconv_input_channels": inputs, "cropped_deconv_output_channels": outputs,
                "cropped_deconv_input_frames": rows, "cropped_deconv_kernel_size": taps,
                "cropped_deconv_stride": rate, "cropped_deconv_padding": 0,
                "cropped_deconv_output_padding": 0, "cropped_deconv_right_crop": rate,
                "cropped_deconv_output_frames": emitted,
            }, declare(stem, [inputs, outputs, taps], outputs))

    prefix = "mimi.decoder.model."
    buffer("seanet_channel_input", width, length)
    ops.append(transpose("seanet_channel_input", "output", length, width))
    source = conv("seanet_ingress", "seanet_channel_input", width, channels, length, 7, prefix + "0.conv")
    for layer, rate in enumerate(rates):
        name = f"seanet{layer}_"
        activated = elu(name + "pre_elu", source, channels, length)
        up = upsample(name + "upsample", activated, channels, channels // 2, length, rate,
                      prefix + f"{2 + 3 * layer}.convtr")
        length *= rate
        channels //= 2
        stem = prefix + f"{3 + 3 * layer}.block."
        first = elu(name + "res_elu1", up, channels, length)
        first = conv(name + "res_conv1", first, channels, channels // 2, length, 3, stem + "1.conv")
        second = elu(name + "res_elu2", first, channels // 2, length)
        delta = conv(name + "res_conv2", second, channels // 2, channels, length, 1, stem + "3.conv")
        count = channels * length
        source = append(name + "residual", channels, length, "add_rows_checked", "add_rows_checked_f32",
            {"left": up, "right": delta}, {"N": count}, {
                "left_elements": count, "right_elements": count, "output_elements": count, "elements": count,
            })
    activated = elu("seanet_final_elu", source, channels, length)
    conv("pcm", activated, channels, 1, length, 3, prefix + f"{2 + 3 * len(rates)}.conv")
    graph["contract"]["runtime_invariants"].update(
        pcm_samples=frames * stride * prod(rates), pcm_sample_rate=24000, pcm_channels=1,
    )
    return graph, config, weights


def build_from_latents(frames, *, avx2_conv=False):
    graph, config, weights = build_circuit(frames, avx2_conv=avx2_conv)
    ingress, _, latent_weights = ingress_circuit(frames)
    graph["name"] = "phonon31m_latent_to_pcm"
    graph["native_entry"]["function"] = "ck_phonon_latent_to_pcm"
    graph["activation_buffers"].update(ingress["activation_buffers"])
    graph["activation_buffers"]["codec_channel_features"] = {"shape": [512, frames]}
    graph["activation_bindings"].update({name: name for name in graph["activation_buffers"]})
    ops = graph["block_types"]["block"]["body"]["ops"]
    ops[0]["graph_slots"]["inputs"]["input"] = "chunk_with_history"
    ops[:0] = [
        *ingress["block_types"]["block"]["body"]["ops"],
        transpose("codec_channel_features", "codec_features", frames, 512),
        zero_pad("chunk_with_history", "codec_channel_features", 512, frames, 1),
    ]
    return graph, config, {**latent_weights, **weights}
