"""Expand dense and shared expert sections using the same checked projection graph."""

from version.v8.scripts.checked_sequence_v8 import V8, Sequence, read


def decoder(context=256, *, template=None):
    root = V8 / "circuits"
    spec = template or read(root / "components/deepseek_lite.json")
    if type(context) is not int or not 1 <= context <= spec["capacity"]:
        raise ValueError("context outside checked budget")
    d = dict(spec["dimensions"])
    h, width = d["heads"], d["nope"] + d["rope"]
    if h * width > 8192 or d["value"] > width or d["rope"] % 2 or d["top_k"] > d["experts"]:
        raise ValueError("invalid attention or expert shape")
    d.update(
        queries=h * width,
        compressed=d["latent"] + d["rope"],
        expanded=h * (d["nope"] + d["value"]),
        bank_rows=2 * h,
        bank_stride=context * width,
        context=context,
        mix=h * d["value"],
        expert_elements=d["width"] * d["expert_width"],
    )
    contracts = {}
    for key in ("wide_decoder", "short_conv", "latent_attention"):
        contracts.update(read(root / f"shared/{key}.json"))
    seq = Sequence(spec["name"], dict(spec, dimensions=d), contracts).section("embedding")
    for i in range(spec["layers"]):
        prefix = f"model.layers.{i}."
        seq.section("attention", prefix)
        routed = i >= spec["dense_layers"]
        d["mlp_width"] = d["shared_width" if routed else "dense_width"]
        seq.section("dense", prefix + ("mlp.shared_experts." if routed else "mlp."))
        if routed:
            seq.section("routed", prefix + "mlp.")
        seq.section("post", prefix)
    return seq.section("head")
