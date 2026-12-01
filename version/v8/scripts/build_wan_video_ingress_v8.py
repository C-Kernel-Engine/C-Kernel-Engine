"""Declare checked Wan-style video patch ingress and causal encoder ingress and its initial residual blocks."""

from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(frames, height, width, *, patch=2, channels=3, out_channels=160, kernel=(3, 3, 3), residual_blocks=0):
    dims = [frames, height, width, patch, channels, out_channels, *kernel]
    if (any(type(n) is not int or not 1 <= n <= 65536 for n in dims)
            or type(residual_blocks) is not int or not 0 <= residual_blocks <= 2
            or height % patch or width % patch or len(kernel) != 3
            or not kernel[1] % 2 or not kernel[2] % 2):
        raise ValueError("invalid video ingress geometry")
    packed = channels * patch * patch
    h, w = height // patch, width // patch
    kt, kh, kw = kernel
    if max(channels * frames * height * width, out_channels * frames * h * w,
           out_channels * packed * kt * kh * kw,
           27 * out_channels**2 if residual_blocks else 0) > 1 << 28:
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
    out_count = out_channels * frames * h * w
    weights = {}

    def convolution(name, source, output, in_channels, taps):
        kernel_t, kernel_h, kernel_w = taps
        weight_shape = [out_channels, in_channels, *taps]
        conv = operation("video_causal_conv3d_bf16_checked", {"input": source}, output,
            {"C": in_channels, "O": out_channels, "T": frames, "H": h, "W": w,
             "U": kernel_t, "V": kernel_h, "K": kernel_w}, {
                "input_elements": in_channels * frames * h * w,
                "weight_elements": out_channels * in_channels * kernel_t * kernel_h * kernel_w,
                "bias_elements": out_channels, "output_elements": out_count, "staged_elements": out_count,
                "channels": in_channels, "out_channels": out_channels, "frames": frames, "height": h, "width": w,
                "kernel_t": kernel_t, "kernel_h": kernel_h, "kernel_w": kernel_w,
            })
        conv["weight_refs"] = {"weight": f"{name}.weight", "bias": f"{name}.bias"}
        weights[f"{name}.weight"] = (weight_shape, "BF16")
        weights[f"{name}.bias"] = ([out_channels], "BF16")
        return conv

    source = "stem" if residual_blocks else "output"
    ops = [patchify, convolution("encoder.conv_in", "packed", source, packed, kernel)]
    if residual_blocks:
        shapes[source] = shapes["output"]
    flat_dims = {"N": out_count}
    flat_constants = {"elements": out_count}
    for block in range(residual_blocks):
        name = f"encoder.down_blocks.0.resnets.{block}"
        shortcut = source
        for layer in (1, 2):
            norm_output = f"res{block}_norm{layer}"
            active_output = f"res{block}_silu{layer}"
            conv_output = f"res{block}_conv{layer}"
            for buffer in (norm_output, active_output, conv_output):
                shapes[buffer] = shapes["output"]
            gamma = f"{name}.norm{layer}.gamma"
            norm = operation("channel_l2_scale_bf16_checked", {"input": source}, norm_output,
                {**flat_dims, "C": out_channels, "S": frames * h * w},
                {**flat_constants, "channels": out_channels, "positions": frames * h * w}, "out")
            norm["weight_refs"] = {"gamma": gamma}
            weights[gamma] = ([out_channels, 1, 1, 1], "BF16")
            ops.extend([
                norm,
                operation("silu_bf16_checked", {"input": norm_output}, active_output,
                          flat_dims, flat_constants, "out"),
                convolution(f"{name}.conv{layer}", active_output, conv_output, out_channels, (3, 3, 3)),
            ])
            source = conv_output
        output = "output" if block + 1 == residual_blocks else f"res{block}_out"
        shapes[output] = shapes["output"]
        ops.append(operation("add_bf16_checked", {"left": shortcut, "right": source},
                             output, flat_dims, flat_constants, "out"))
        source = output

    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}
    graph["block_types"]["block"]["body"]["ops"] = ops
    config = dict(num_layers=1, embed_dim=out_channels, num_heads=1, num_kv_heads=1, head_dim=out_channels,
                  intermediate_size=out_channels, context_length=frames, max_seq_len=frames,
                  activation_buffer_dtypes=dict.fromkeys(shapes, "bf16"))
    return graph, config, weights
