"""MiMo dense target and hidden-first draft declarations for checked v8."""
from version.v8.scripts.nextn_decoder_v8 import decoder


def dense_decoder(config, capacity, *, draft):
    w, n, v = (config[key] for key in ("hidden_size", "intermediate_size", "vocab_size"))
    h, kv, d = (config[key] for key in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    eps, theta = config["rms_norm_eps"], config["rope_theta"]
    layers = config["num_hidden_layers"]
    if (any(type(x) is not int or x <= 0 for x in (w, n, v, h, kv, d, layers, capacity))
            or w != h*d or h % kv or d % 2 or not 0 < eps < 1 or not 1 < theta < 1e12
            or capacity > config["max_position_embeddings"] or config["model_type"] != "mimo"
            or config["hidden_act"] != "silu" or config["attention_bias"] is not True
            or config["tie_word_embeddings"] is not False or config.get("use_sliding_window")
            or config.get("use_mrope") or config.get("rope_scaling")
            or type(config["num_nextn_predict_layers"]) is not int or config["num_nextn_predict_layers"] != 1):
        raise ValueError("unsupported dense MTP configuration")
    return decoder(config, capacity, draft=draft, prefix="model.mtp_layers.0.",
                   joins=("hnorm", "enorm"), ingress=("token_layernorm", "hidden_layernorm", "input_proj"),
                   table="model.embed_tokens", final="final_layernorm", head="lm_head", rotary=d)
