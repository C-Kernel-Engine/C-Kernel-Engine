"""Declare checked Wan-style video patch ingress and causal encoder stem."""

from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(frames, height, width, *, patch=2, channels=3, out_channels=160, kernel=(3, 3, 3)):
    dims = [frames, height, width, patch, channels, out_channels, *kernel]
    if (any(type(n) is not int or not 1 <= n <= 65536 for n in dims)
            or height % patch or width % patch or len(kernel) != 3
            or not kernel[1] % 2 or not kernel[2] % 2):
        raise ValueError("invalid video ingress geometry")
    packed = channels * patch * patch
    h, w = height // patch, width // patch
    kt, kh, kw = kernel
    if max(channels * frames * height * width, out_channels * frames * h * w,
           out_channels * packed * kt * kh * kw) > 1 << 28:
        raise ValueError("video ingress arena exceeds the declared bound")
    graph = projection_graph(1, w, out_channels)
    graph["name"] = "wan_video_ingress"
    graph["native_entry"]["function"] = "ck_wan_video_ingress"
    shapes = {"video": [channels, frames, height, width], "packed": [packed, frames, h, w],
              "output": [out_channels, frames, h, w]}
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}

    def operation(name, inputs, output, dimensions, constants):
        return {
            "id": output, "op": name, "kernel": name, "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": {"output": output}},
            "params": {**dimensions, "call_constants": constants},
        }

    elements = channels * frames * height * width
    patchify = operation("video_space_to_depth_bf16_checked", {"input": "external:video"}, "packed",
        {"C": channels, "T": frames, "H": height, "W": width, "P": patch}, {
            "input_elements": elements, "output_elements": elements, "channels": channels,
            "frames": frames, "height": height, "width": width, "patch": patch,
        })
    out_count = out_channels * frames * h * w
    conv = operation("video_causal_conv3d_bf16_checked", {"input": "packed"}, "output",
        {"C": packed, "O": out_channels, "T": frames, "H": h, "W": w, "U": kt, "V": kh, "K": kw}, {
            "input_elements": elements, "weight_elements": out_channels * packed * kt * kh * kw,
            "bias_elements": out_channels, "output_elements": out_count, "staged_elements": out_count,
            "channels": packed, "out_channels": out_channels, "frames": frames, "height": h, "width": w,
            "kernel_t": kt, "kernel_h": kh, "kernel_w": kw,
        })
    conv["weight_refs"] = {"weight": "encoder.conv_in.weight", "bias": "encoder.conv_in.bias"}
    graph["block_types"]["block"]["body"]["ops"] = [patchify, conv]
    config = dict(num_layers=1, embed_dim=out_channels, num_heads=1, num_kv_heads=1, head_dim=out_channels,
                  intermediate_size=out_channels, context_length=frames, max_seq_len=frames,
                  activation_buffer_dtypes=dict.fromkeys(shapes, "bf16"))
    weights = {"encoder.conv_in.weight": ([out_channels, packed, kt, kh, kw], "BF16"),
               "encoder.conv_in.bias": ([out_channels], "BF16")}
    return graph, config, weights
