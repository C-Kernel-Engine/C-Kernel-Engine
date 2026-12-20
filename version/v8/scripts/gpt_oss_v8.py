"""Lower the shared GPT-OSS text decoder from the checked section declarations."""

from version.v8.scripts.checked_sequence_v8 import V8, Sequence, read


def decoder(variant="20b", context=128, *, template=None):
    root = V8 / "circuits"
    spec = template or read(root / "components/gpt_oss.json")
    family = spec["variants"][variant]
    if type(context) is not int or not 1 <= context <= spec["capacity"]:
        raise ValueError("context outside checked budget")
    d = dict(spec["dimensions"])
    width, inner, head = d["width"], d["dense_width"], d["head_width"]
    if width % 32 or inner % 32 or d["heads"] % d["kv_heads"] or head % 8:
        raise ValueError("incompatible MXFP4 or attention shape")
    d.update(
        experts=family["experts"],
        context=context,
        pair_width=2 * inner,
        down_bytes=width * inner // 2,
        down_scales=width * inner // 32,
        up_bytes=width * inner,
        up_scales=width * inner // 16,
        queries=head * d["heads"],
        cache_width=2 * head * d["kv_heads"],
        packed=head * (d["heads"] + 2 * d["kv_heads"]),
    )
    contracts = {**read(root / "shared/wide_decoder.json"), **read(root / "shared/sink_moe.json")}
    seq = Sequence(
        spec["name"] + "_" + variant, dict(spec, dimensions=d, artifacts=family["artifacts"]), contracts
    )
    seq.section("embedding")
    for i in range(family["layers"]):
        d["window"] = min(context, d[spec["windows"][i % len(spec["windows"])]])
        seq.section("block", f"block.{i}.")
    return seq.section("head")
