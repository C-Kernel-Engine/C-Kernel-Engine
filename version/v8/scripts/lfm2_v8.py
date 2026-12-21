"""Expand the pinned short convolution and GQA schedule."""

from version.v8.scripts.checked_sequence_v8 import V8, Sequence, read


def decoder(context=512, *, template=None, model=None):
    root = V8 / "circuits"
    spec = template or read(root / "components/lfm2.json")
    if model is not None and model != spec["name"]:
        variant = spec.get("variants", {}).get(model)
        if variant is None:
            raise ValueError(f"unknown LFM2 checkpoint {model}")
        spec = dict(spec, name=model, revision=variant["revision"],
                    artifacts=variant["artifacts"],
                    dimensions={**spec["dimensions"], **variant["dimensions"]})
    if type(context) is not int or not 1 <= context <= spec["capacity"]:
        raise ValueError("context outside checked budget")
    d = dict(spec["dimensions"])
    kv = d["kv_heads"] * d["head_width"]
    if d["width"] != d["heads"] * d["head_width"] or d["heads"] % d["kv_heads"] or d["taps"] != 3:
        raise ValueError("incompatible short convolution or GQA shapes")
    d.update(triple=3 * d["width"], kv=kv, cache_width=2 * kv, packed=d["width"] + 2 * kv, context=context)
    contracts = {**read(root / "shared/wide_decoder.json"), **read(root / "shared/short_conv.json")}
    seq = Sequence(spec["name"], dict(spec, dimensions=d), contracts)
    seq.section("embedding")
    for layer, kind in enumerate(spec["pattern"]):
        if kind not in ("conv", "full_attention"):
            raise ValueError(f"unsupported block {kind}")
        for part in ("pre", kind, "post"):
            seq.section(part, f"model.layers.{layer}.")
    return seq.section("head")
