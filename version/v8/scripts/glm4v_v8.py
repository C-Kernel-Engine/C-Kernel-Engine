"""Checked GLM-4.6V-Flash language decoder for equal-axis text positions."""

from version.v8.scripts.checked_sequence_v8 import V8, Sequence, read


def decoder(context=256, *, template=None):
    root = V8 / "circuits"
    spec = template or read(root / "components/glm4v.json")
    if type(context) is not int or not 1 <= context <= spec["capacity"]:
        raise ValueError("context outside checked budget")
    d = dict(spec["dimensions"])
    if (d["width"] != d["heads"] * d["head_width"] or not d["kv_heads"]
            or d["heads"] % d["kv_heads"] or d["rotary"] % 2
            or not 0 < d["rotary"] <= d["head_width"]):
        raise ValueError("incompatible partial rotary or GQA axes")
    kv = d["kv_heads"] * d["head_width"]
    d.update(kv=kv, cache_width=2 * kv, packed=d["width"] + 2 * kv,
             pair_width=2 * d["dense_width"], context=context)
    contracts = {}
    for name in ("wide_decoder", "sink_moe", "short_conv", "partial_rotary"):
        contracts.update(read(root / f"shared/{name}.json"))
    seq = Sequence(spec["name"], dict(spec, dimensions=d), contracts).section("embedding")
    for i in range(spec["layers"]):
        prefix = f"model.language_model.layers.{i}."
        seq.section("attention", prefix).section("mlp", prefix)
    return seq.section("head")
