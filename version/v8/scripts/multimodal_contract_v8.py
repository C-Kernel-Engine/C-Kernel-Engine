"""Checkpoint declarations only. These signals never authorize a vision or MTP runtime."""


def text_config(config):
    for key in ("text_config", "llm_config"):
        if isinstance(config.get(key), dict):
            return config[key]
    return config


def declarations(config):
    thinker = config.get("thinker_config")
    containers = [config]
    if isinstance(thinker, dict):
        containers.append(thinker)
    visual = any(
        isinstance(c.get("vision_config"), dict)
        or isinstance(c.get("vision_encoder"), dict)
        or any(
            isinstance(c.get(k), str) and c[k].strip()
            for k in ("mm_vision_tower", "vision_backbone_name")
        )
        for c in containers
    )
    audio = any(
        isinstance(c.get(k), dict)
        for c in containers
        for k in ("audio_config", "sound_config", "audio_decoder_config")
    )
    names = ("num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers")
    sources = [*containers, *(text_config(c) for c in containers)]
    counts = [
        obj[key]
        for obj in sources
        for key in names
        if obj.get(key) is not None
    ]
    counts.extend(
        obj["mtp"][key]
        for obj in sources
        for key in ("num_hidden_layers", "n_layers")
        if isinstance(obj.get("mtp"), dict) and key in obj["mtp"]
    )
    if any(type(n) is not int or n < 0 for n in counts) or len(set(counts)) > 1:
        draft = "conflict"
    elif counts:
        draft = "declared" if counts[0] else "disabled"
    elif config.get("architectures") == ["LiLiCorrDraftModel"]:
        draft = "lilicorr"
    elif config.get("model_type") in ("gemma4_assistant", "gemma4_unified_assistant"):
        draft = "assistant"
    else:
        draft = "unspecified"
    return {
        "vision": visual,
        "audio": audio,
        "draft": draft,
        "steps": counts[0] if draft in ("declared", "disabled") else None,
    }


def precision(config):
    """Report the checkpoint's advertised encoding, never an inferred execution dtype."""
    text = text_config(config)
    for obj in (config, text):
        q = obj.get("quantization_config")
        if isinstance(q, dict):
            return str(q.get("quant_algo") or q.get("quant_method") or "quantized")
    for obj in (text, config):
        for key in ("dtype", "torch_dtype"):
            if isinstance(obj.get(key), str):
                return obj[key]
    return "unspecified"
