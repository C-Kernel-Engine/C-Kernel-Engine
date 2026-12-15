"""Single-layer latent-attention NextN with grouped routing and YaRN."""
import math

from version.v8.scripts.glm_mtp_v8 import routed_decoder


def yarn_parameters(c):
    y = c["rope_scaling"]
    width = c["qk_rope_head_dim"]

    def boundary(rotations):
        return width * math.log(y["original_max_position_embeddings"] / (2 * math.pi * rotations)) / (
            2 * math.log(c["rope_theta"]))

    low = max(math.floor(boundary(y["beta_fast"])), 0)
    high = min(math.ceil(boundary(y["beta_slow"])), width-1)
    if low >= high:
        raise ValueError("invalid rotary ramp")
    return dict(factor=float(y["factor"]), low=float(low), high=float(high))


def deepseek_decoder(config, capacity, *, draft):
    c = config.copy()
    q = c["quantization_config"]
    if (q["fmt"] != "e4m3" or q["weight_block_size"] != [128, 128] or q["quant_method"] != "fp8"
            or q["activation_scheme"] != "dynamic"):
        raise ValueError("unsupported checkpoint quantization")
    y = c["rope_scaling"]
    if (c["model_type"] != "deepseek_v3" or c["attention_bias"] is not False
            or c["tie_word_embeddings"] is not False or c["norm_topk_prob"] is not True
            or c["scoring_func"] != "sigmoid" or c["topk_method"] != "noaux_tc"
            or c["hidden_act"] != "silu" or not 1 < c["rope_theta"] < 1e12
            or not 0 < c["rms_norm_eps"] < 1 or not 0 < c["routed_scaling_factor"] < 1e6
            or type(capacity) is not int or not 0 < capacity <= c["max_position_embeddings"]
            or any(type(c[k]) is not int or c[k] != 1 for k in
                   ("moe_layer_freq", "num_nextn_predict_layers", "n_shared_experts"))
            or not y or y["type"] != "yarn" or y["mscale"] != 1 or y["mscale_all_dim"] != 1
            or not 1 < y["factor"] < 1e6 or not 0 < y["beta_slow"] < y["beta_fast"]
            or y["original_max_position_embeddings"] < 1):
        raise ValueError("unsupported latent-attention contract")
    if (any(type(c[k]) is not int or c[k] <= 0 for k in
            ("num_hidden_layers", "num_attention_heads", "hidden_size", "q_lora_rank", "kv_lora_rank",
             "intermediate_size", "moe_intermediate_size", "n_routed_experts", "num_experts_per_tok",
             "vocab_size", "n_group", "topk_group", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"))
            or c["qk_rope_head_dim"] % 2 or c["n_routed_experts"] % c["n_group"]
            or c["n_routed_experts"] > 1024 or c["topk_group"] > c["n_group"]
            or c["num_experts_per_tok"] > c["topk_group"]*(c["n_routed_experts"]//c["n_group"])
            or not 0 <= c["first_k_dense_replace"] < c["num_hidden_layers"]):
        raise ValueError("invalid grouped dimensions")
    c.update(num_key_value_heads=c["num_attention_heads"], head_dim=c["qk_nope_head_dim"]+c["qk_rope_head_dim"])
    if c["v_head_dim"] > c["head_dim"]:
        raise ValueError("invalid value width")
    return routed_decoder(c, capacity, draft, True)


def expand_e4m3(raw, scales):
    """Convert E4M3FN bytes once, preserving the two independent 128 axes."""
    import numpy as np

    if (raw.ndim != 2 or raw.dtype != np.uint8 or scales.dtype != np.float32
            or scales.shape != tuple((n+127)//128 for n in raw.shape)
            or not np.isfinite(scales).all() or (scales <= 0).any()):
        raise ValueError("invalid E4M3 block scales")
    bits = np.arange(256)
    exponent, mantissa = (bits >> 3) & 15, bits & 7
    value = np.ldexp(np.where(exponent, 8+mantissa, mantissa).astype("f4"),
                     np.maximum(exponent, 1)-10)
    table = np.where(bits & 128, -value, value)
    table[[127, 255]] = np.nan
    for i in range(0, raw.shape[0], 128):
        scaled = table[raw[i:i+128]] * scales[i//128].repeat(128)[:raw.shape[1]]
        if not np.isfinite(scaled).all():
            raise ValueError("nonfinite E4M3 matrix")
        yield scaled
