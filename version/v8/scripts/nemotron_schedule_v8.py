"""Resolve the backbone schedule independently of optional MTP layers."""

KINDS = {"M": "mamba", "*": "attention", "-": "mlp", "E": "moe"}


def backbone_layers(text, count):
    if count <= 0:
        raise ValueError("num_hidden_layers must be positive")
    pattern = "".join(str(text.get("hybrid_override_pattern") or "").split())
    legacy = [KINDS.get(ch, "unknown") for ch in pattern]
    if "layers_block_type" not in text:
        if not legacy:
            return ["mamba"] * count
        layers = legacy
    else:
        layers = text["layers_block_type"]
        if not isinstance(layers, list) or not layers:
            raise ValueError("layers_block_type must be a nonempty list")
        if legacy and legacy != layers:
            raise ValueError("conflicting layers_block_type and hybrid_override_pattern")
    if len(layers) != count:
        raise ValueError(f"backbone schedule length {len(layers)} != num_hidden_layers {count}")
    if any(kind not in KINDS.values() for kind in layers):
        raise ValueError("unknown Nemotron-H layer kind")
    return list(layers)


def mixed_weights(config):
    quant = config.get("quantization_config") or {}
    return isinstance(quant, dict) and quant.get("quant_algo") == "MIXED_PRECISION"
