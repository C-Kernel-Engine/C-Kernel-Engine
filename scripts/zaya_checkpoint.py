"""CPU preparation of released ZAYA weights and rotary tables before serving."""

import json
from collections import defaultdict
from pathlib import Path

from version.v8.scripts.build_zaya_decoder_v8 import build_decoder
from version.v8.scripts.zaya_resident_v8 import ResidentDecoder


def load_weights(checkpoint, schema):
    import torch
    from safetensors import safe_open

    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    shards = defaultdict(list)
    for key in schema:
        shards[index[key]].append(key)
    weights = {}
    for file, keys in shards.items():
        if Path(file).name != file:
            raise ValueError("expected a local shard filename")
        with safe_open(checkpoint / file, framework="pt", device="cpu") as source:
            for key in keys:
                value = source.get_tensor(key)
                weights[key] = (
                    value.view(torch.uint16).numpy() if value.dtype == torch.bfloat16 else value.numpy()
                )
    return weights


def decoder_geometry(config):
    if (
        config["model_type"] != "zaya"
        or config["num_experts_per_tok"] != 1
        or set(config["layer_types"]) != {"hybrid"}
        or not config["tie_word_embeddings"]
        or config["attention_bias"]
        or config["lm_head_bias"]
        or config["rope_parameters"]["hybrid"]["rope_theta"] != 5000000
        or config["rope_parameters"]["hybrid"]["rope_type"] != "default"
    ):
        raise ValueError("checkpoint does not match the supported replay graph")
    return dict(
        width=config["hidden_size"],
        layers=config["num_hidden_layers"],
        vocab=config["vocab_size"],
        heads=config["num_attention_heads"],
        kv_heads=config["num_key_value_heads"],
        head_dim=config["head_dim"],
        rotary_dim=int(config["head_dim"] * config["partial_rotary_factor"]),
        router_width=config["router_hidden_size"],
        experts=config["num_experts"],
        expert_inner=config["moe_intermediate_size"],
        epsilon=config["rms_norm_eps"],
    )


def rope_tables(torch, start, stop, rotary_dim):
    """Use the publisher's FP32 frequency reciprocal and multiply order."""
    positions = torch.arange(start, stop, dtype=torch.float32)
    powers = torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim
    inverse_frequency = 1.0 / (5000000.0**powers)
    angles = positions[:, None] * inverse_frequency[None, :]
    return angles.cos().bfloat16(), angles.sin().bfloat16()


def packed_cpu_profile():
    flags = set(Path("/proc/cpuinfo").read_text().split())
    if "avx512_bf16" in flags:
        return "packed_avx512_bf16"
    if {"avx2", "fma"} <= flags:
        return "packed_avx2_fma"
    raise ValueError("packed ZAYA requires AVX512 BF16 or AVX2 with FMA")


def prepare(checkpoint, directory, capacity):
    import torch
    from safetensors import safe_open

    if not 1 <= capacity <= 2048:
        raise ValueError("resident context must be between 1 and 2048")
    packed_cpu_profile()
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("single_forward") != dict(
        block_size=16, draft_head_type="dspark_markov", markov_rank=256, mask_token_id=4
    ):
        raise ValueError("expected ZAYA1.5 diffusion weights")
    geometry = decoder_geometry(config)
    geometry.update(packed=True, reference_arithmetic=True)
    _, _, schema = build_decoder(24, diffusion=True, prefix_rows=capacity, **geometry)
    projection = "diffusion_output_layer.weight"
    del schema[projection]
    weights = load_weights(checkpoint, schema)
    with safe_open(checkpoint / "draft-heads.safetensors", framework="pt", device="cpu") as source:

        def bits(key):
            tensor = source.get_tensor(key)
            if tensor.dtype != torch.bfloat16:
                raise ValueError(f"expected BF16 {key}")
            return tensor.view(torch.uint16).numpy()

        weights[projection] = bits(projection)
        w1 = bits("diffusion_markov_head.w1")
        w2 = bits("diffusion_markov_head.w2").T.copy()
    if w1.shape != (geometry["vocab"], 256) or w2.shape != w1.shape:
        raise ValueError("invalid rank-256 Markov head")
    rope = tuple(
        x.view(torch.uint16).numpy() for x in rope_tables(torch, 0, capacity + 16, geometry["rotary_dim"])
    )
    return ResidentDecoder(directory, geometry, capacity, weights, w1, w2, rope)
