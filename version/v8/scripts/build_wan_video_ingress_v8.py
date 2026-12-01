"""Declare checked Wan-style video patch ingress and the causal encoder through Gaussian moments."""

from math import prod

from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(frames, height, width, *, patch=2, channels=3, out_channels=160, kernel=(3, 3, 3),
                  residual_blocks=0, spatial_downsample=False, second_stage_channels=None, final_stage_channels=None, latent_channels=None):
    dims = [frames, height, width, patch, channels, out_channels, *kernel]
    if (any(type(n) is not int or not 1 <= n <= 65536 for n in dims)
            or type(residual_blocks) is not int or not 0 <= residual_blocks <= 2
            or height % patch or width % patch or len(kernel) != 3
            or not kernel[1] % 2 or not kernel[2] % 2):
        raise ValueError("invalid video ingress geometry")
    packed = channels * patch * patch
    h, w = height // patch, width // patch
    kt, kh, kw = kernel
    if type(spatial_downsample) is not bool or (spatial_downsample and (residual_blocks != 2 or h % 2 or w % 2)):
        raise ValueError("spatial downsampling requires both residual blocks and an even patch grid")
    if second_stage_channels is not None and (
            type(second_stage_channels) is not int or not 1 <= second_stage_channels <= 65536
            or not spatial_downsample or h % 4 or w % 4 or frames % 4 != 1
            or (out_channels * 8) % second_stage_channels):
        raise ValueError("invalid second encoder stage geometry")
    if final_stage_channels is not None and (
            type(final_stage_channels) is not int or not 1 <= final_stage_channels <= 65536
            or second_stage_channels is None or h % 8 or w % 8
            or (second_stage_channels * 8) % final_stage_channels):
        raise ValueError("invalid final encoder stage geometry")
    if latent_channels is not None and (
            type(latent_channels) is not int or not 1 <= latent_channels <= 32768
            or final_stage_channels is None):
        raise ValueError("latent projection requires the complete encoder down stack")
    if max(4 * (latent_channels or 0)**2, (latent_channels or 0) * (final_stage_channels or 0) * 54,
           channels * frames * height * width, out_channels * frames * h * w,
           (second_stage_channels or 0) * frames * (h // 2) * (w // 2),
           (final_stage_channels or 0) * ((frames + 1) // 2) * (h // 4) * (w // 4),
           out_channels * packed * kt * kh * kw,
           27 * max(out_channels, second_stage_channels or 0, final_stage_channels or 0)**2 if residual_blocks else 0) > 1 << 28:
        raise ValueError("video ingress arena exceeds the declared bound")
    graph = projection_graph(1, w, out_channels)
    graph["name"] = "wan_video_ingress"
    graph["native_entry"]["function"] = "ck_wan_video_ingress"
    shapes = {"video": [channels, frames, height, width], "packed": [packed, frames, h, w],
              "output": [out_channels, frames, h, w]}

    def operation(name, inputs, output, dimensions, constants, output_slot="output"):
        return {
            "id": output, "op": name, "kernel": name, "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": {output_slot: output}},
            "params": {**dimensions, "call_constants": constants},
        }

    elements = channels * frames * height * width
    patchify = operation("video_space_to_depth_bf16_checked", {"input": "external:video"}, "packed",
        {"C": channels, "T": frames, "H": height, "W": width, "P": patch}, {
            "input_elements": elements, "output_elements": elements, "channels": channels,
            "frames": frames, "height": height, "width": width, "patch": patch,
        })
    weights = {}
    ops = [patchify]

    def convolution(name, source, output, output_channels, taps, *, spatial_weight=False):
        in_channels, t, height, width = shapes[source]
        kt, kh, kw = taps
        weight_shape = [output_channels, in_channels, *taps]
        shapes[output] = [output_channels, t, height, width]
        output_count = prod(shapes[output])
        conv = operation("video_causal_conv3d_bf16_checked", {"input": source}, output,
            {"C": in_channels, "O": output_channels, "T": t, "H": height, "W": width, "U": kt, "V": kh, "K": kw}, {
                "input_elements": prod(shapes[source]), "weight_elements": prod(weight_shape),
                "bias_elements": output_channels, "output_elements": output_count, "staged_elements": output_count,
                "channels": in_channels, "out_channels": output_channels, "frames": t, "height": height, "width": width,
                "kernel_t": kt, "kernel_h": kh, "kernel_w": kw,
            })
        conv["weight_refs"] = {"weight": f"{name}.weight", "bias": f"{name}.bias"}
        weights[f"{name}.weight"] = (weight_shape[:2] + weight_shape[3:] if spatial_weight else weight_shape, "BF16")
        weights[f"{name}.bias"] = ([output_channels], "BF16")
        ops.append(conv)
        return output

    def add(left, right, output):
        shapes[output] = shapes[left]
        elements = prod(shapes[left])
        ops.append(operation("add_bf16_checked", {"left": left, "right": right}, output,
                             {"N": elements}, {"elements": elements}, "out"))
        return output

    def normalize(source, output, gamma, *, spatial_weight=False):
        channels, t, height, width = shapes[source]
        positions = t * height * width
        elements = channels * positions
        shapes[output] = shapes[source]
        norm = operation("channel_l2_scale_bf16_checked", {"input": source}, output,
            {"N": elements, "C": channels, "S": positions},
            {"elements": elements, "channels": channels, "positions": positions}, "out")
        norm["weight_refs"] = {"gamma": gamma}
        weights[gamma] = ([channels, 1, 1] if spatial_weight else [channels, 1, 1, 1], "BF16")
        ops.append(norm)
        return output

    def silu(source, output):
        shapes[output] = shapes[source]
        elements = prod(shapes[source])
        ops.append(operation("silu_bf16_checked", {"input": source}, output,
                             {"N": elements}, {"elements": elements}, "out"))
        return output

    def residual(name, tag, source, output, output_channels):
        shortcut = source
        if shapes[source][0] != output_channels:
            shortcut = convolution(f"{name}.conv_shortcut", source, f"{tag}_shortcut", output_channels, (1, 1, 1))
        for layer in (1, 2):
            norm = normalize(source, f"{tag}_norm{layer}", f"{name}.norm{layer}.gamma")
            active = silu(norm, f"{tag}_silu{layer}")
            source = convolution(f"{name}.conv{layer}", active, f"{tag}_conv{layer}", output_channels, (3, 3, 3))
        return add(shortcut, source, output)

    def downsample(index, source, skip, output, *, temporal):
        name = f"encoder.down_blocks.{index}.downsampler"
        tag = "" if index == 0 else f"stage{index}_"
        output_channels, t, height, width = shapes[source]
        oh, ow = height // 2, width // 2
        spatial = f"{tag}spatial"
        shapes[spatial] = [output_channels, t, oh, ow]
        resized = prod(shapes[spatial])
        weight_shape = [output_channels, output_channels, 3, 3]
        conv = operation("video_spatial_conv2d_bf16_checked", {"input": source}, spatial,
            {"C": output_channels, "O": output_channels, "T": t, "H": height, "W": width,
             "X": oh, "Y": ow, "V": 3, "K": 3}, {
                "input_elements": prod(shapes[source]), "weight_elements": prod(weight_shape),
                "bias_elements": output_channels, "output_elements": resized, "staged_elements": resized,
                "channels": output_channels, "out_channels": output_channels, "frames": t,
                "height": height, "width": width, "out_height": oh, "out_width": ow,
                "kernel_h": 3, "kernel_w": 3, "pad_bottom": 1, "pad_right": 1, "stride": 2,
            })
        conv["weight_refs"] = {role: f"{name}.resample.1.{role}" for role in ("weight", "bias")}
        weights[conv["weight_refs"]["weight"]] = (weight_shape, "BF16")
        weights[conv["weight_refs"]["bias"]] = ([output_channels], "BF16")
        ops.append(conv)
        source = spatial
        temporal_factor = 2 if temporal else 1
        ot = 1 + (t - 1) // temporal_factor
        result_shape = [output_channels, ot, oh, ow]
        if temporal:
            filtered = convolution(f"{name}.time_conv", spatial, f"{tag}time_conv", output_channels, (3, 1, 1))
            source = f"{tag}strided"
            shapes[source] = result_shape
            ops.append(operation("video_temporal_stride_bf16_checked", {"first": spatial, "filtered": filtered}, source,
                {"C": output_channels, "T": t, "U": ot, "H": oh, "W": ow}, {
                    "input_elements": resized, "output_elements": prod(result_shape), "channels": output_channels,
                    "frames": t, "height": oh, "width": ow, "out_frames": ot, "stride": temporal_factor,
                }))
        averaged = f"{tag}averaged"
        shapes[averaged] = result_shape
        input_channels = shapes[skip][0]
        ops.append(operation("video_block_mean_bf16_checked", {"input": skip}, averaged,
            {"C": input_channels, "O": output_channels, "T": t, "U": ot,
             "H": height, "W": width, "X": oh, "Y": ow}, {
                "input_elements": prod(shapes[skip]), "output_elements": prod(result_shape),
                "channels": input_channels, "out_channels": output_channels, "frames": t, "out_frames": ot,
                "height": height, "width": width, "out_height": oh, "out_width": ow,
                "temporal_factor": temporal_factor, "spatial_factor": 2,
            }))
        return add(source, averaged, output)

    source = convolution("encoder.conv_in", "packed", "stem" if residual_blocks else "output",
                         out_channels, kernel)
    for block in range(residual_blocks):
        tag = f"res{block}"
        output = "output" if block + 1 == residual_blocks and not spatial_downsample else f"{tag}_out"
        source = residual(f"encoder.down_blocks.0.resnets.{block}", tag, source, output, out_channels)
    if spatial_downsample:
        source = downsample(0, source, "stem", "output" if second_stage_channels is None else "stage0_out", temporal=False)
    if second_stage_channels is not None:
        later_stages = [second_stage_channels]
        if final_stage_channels is not None:
            later_stages.extend([final_stage_channels, final_stage_channels])
        for stage, stage_channels in enumerate(later_stages, 1):
            skip = source
            for block in range(2):
                tag = f"stage{stage}_res{block}"
                source = residual(f"encoder.down_blocks.{stage}.resnets.{block}",
                                  tag, source, f"{tag}_out", stage_channels)
            if stage < 3:
                output = "output" if stage == len(later_stages) else f"stage{stage}_out"
                source = downsample(stage, source, skip, output, temporal=True)
            else:
                source = add(source, skip, "output" if latent_channels is None else "stage3_out")
    if latent_channels is not None:
        width_channels = final_stage_channels
        mid = residual("encoder.mid_block.resnets.0", "mid_res0", source, "mid_ingress", width_channels)
        name = "encoder.mid_block.attentions.0"
        norm = normalize(mid, "mid_attn_norm", f"{name}.norm.gamma", spatial_weight=True)
        qkv = convolution(f"{name}.to_qkv", norm, "mid_qkv", width_channels * 3, (1, 1, 1), spatial_weight=True)
        channels, t, height, width = shapes[mid]
        positions = height * width
        shapes["mid_attention"] = shapes[mid]
        ops.append(operation("video_spatial_attention_bf16_checked", {"qkv": qkv}, "mid_attention",
            {"C": channels, "T": t, "H": height, "W": width, "S": positions, "Q": channels * 3}, {
                "input_elements": prod(shapes[qkv]), "output_elements": prod(shapes[mid]),
                "positions": positions, "channels": channels, "frames": t,
                "height": height, "width": width, "qkv_channels": channels * 3,
            }))
        projected = convolution(f"{name}.proj", "mid_attention", "mid_projected", width_channels,
                                (1, 1, 1), spatial_weight=True)
        source = add(mid, projected, "mid_residual")
        source = residual("encoder.mid_block.resnets.1", "mid_res1", source, "mid_out", width_channels)
        norm = normalize(source, "head_norm", "encoder.norm_out.gamma")
        active = silu(norm, "head_silu")
        moments = convolution("encoder.conv_out", active, "encoder_moments", 2 * latent_channels, (3, 3, 3))
        convolution("quant_conv", moments, "output", 2 * latent_channels, (1, 1, 1))

    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}
    graph["block_types"]["block"]["body"]["ops"] = ops
    config = dict(num_layers=1, embed_dim=out_channels, num_heads=1, num_kv_heads=1, head_dim=out_channels,
                  intermediate_size=out_channels, context_length=frames, max_seq_len=frames,
                  activation_buffer_dtypes=dict.fromkeys(shapes, "bf16"))
    return graph, config, weights
