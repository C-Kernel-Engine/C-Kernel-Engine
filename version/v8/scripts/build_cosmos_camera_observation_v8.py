"""Declare video-to-vision rows for the Cosmos flow branch."""

from math import prod

from version.v8.scripts.build_wan_video_ingress_v8 import build_circuit as wan_encoder


def build_circuit(frames, height, width, *, base_channels=160, latent_channels=48, model_width=2048,
                  patch=2, clean_frames=1):
    if any(type(n) is not int or n < 1 for n in (base_channels, latent_channels, model_width, patch, clean_frames)):
        raise ValueError("invalid observation geometry")
    graph, config, schema = wan_encoder(
        frames, height, width, out_channels=base_channels, residual_blocks=2, spatial_downsample=True,
        second_stage_channels=2 * base_channels, final_stage_channels=4 * base_channels, latent_channels=latent_channels,
    )
    buffers = graph["activation_buffers"]
    moment_channels, t, h, w = buffers["output"]["shape"]
    if clean_frames > t:
        raise ValueError("clean frame count exceeds the latent clip")
    rows = clean_frames * ((h + patch - 1) // patch) * ((w + patch - 1) // patch)
    features = latent_channels * patch ** 2
    if max(rows, features, model_width) > 65536 or max(rows * model_width, features * model_width) > 1 << 28:
        raise ValueError("camera observation exceeds declared bounds")
    ops = graph["block_types"]["block"]["body"]["ops"]
    ops[-1]["graph_slots"]["outputs"]["output"] = "camera_moments"
    buffers["camera_moments"] = buffers.pop("output")
    buffers["camera_patches"] = {"shape": [rows, features]}
    buffers["vision_prefix"] = {"shape": [rows, model_width]}
    schema.update({
        "camera.latents_mean": ([latent_channels], "BF16"),
        "camera.latents_inv_std": ([latent_channels], "BF16"),
        "proj_in.weight": ([model_width, features], "BF16"),
        "proj_in.bias": ([model_width], "BF16"),
    })
    pack = "video_mean_patch_rows_bf16_checked"
    ops.extend([
        {
            "id": "camera_patches", "op": pack, "kernel": pack, "returns_status": True,
            "graph_slots": {"inputs": {"moments": "camera_moments"}, "outputs": {"output": "camera_patches"}},
            "weight_refs": {"mean": "camera.latents_mean", "inv_std": "camera.latents_inv_std"},
            "params": {"Q": moment_channels, "C": latent_channels, "T": t, "H": h, "W": w, "M": rows, "K": features,
                       "call_constants": {
                           "input_elements": prod((moment_channels, t, h, w)), "output_elements": rows * features,
                           "channels": latent_channels, "moment_channels": moment_channels, "frames": t,
                           "height": h, "width": w, "selected_frames": clean_frames, "patch": patch,
                           "rows": rows, "row_width": features,
                       }},
        },
        {
            "id": "vision_prefix", "op": "linear_rows_bias_bf16_checked",
            "kernel": "linear_rows_bias_bf16_checked", "returns_status": True,
            "graph_slots": {"inputs": {"input": "camera_patches"}, "outputs": {"output": "vision_prefix"}},
            "weight_refs": {"weight": "proj_in.weight", "bias": "proj_in.bias"},
            "params": {"M": rows, "K": features, "N": model_width, "call_constants": {
                "input_elements": rows * features, "weight_elements": model_width * features, "bias_elements": model_width,
                "output_elements": rows * model_width, "staged_elements": rows * model_width,
                "rows": rows, "input_width": features, "output_width": model_width,
            }},
        },
    ])
    graph["activation_bindings"] = {name: name for name in buffers}
    config["activation_buffer_dtypes"] = dict.fromkeys(buffers, "bf16")
    graph["name"] = "cosmos_camera_observation"
    graph["native_entry"]["function"] = "ck_cosmos_camera_observation"
    return graph, config, schema
