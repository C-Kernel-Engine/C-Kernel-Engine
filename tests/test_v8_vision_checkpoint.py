"""Negative and metamorphic cases for checked image checkpoint declarations."""

import io
from types import SimpleNamespace

import pytest

from version.v8.scripts.build_pixtral_encoder_v8 import patch_encoder
from version.v8.scripts.vision_checkpoint_v8 import _aliases, _initializers, _source, contract


def rotary(spec, theta=None, **meta):
    graph = patch_encoder(8, 12, 2, 16, 2, 24, 1, 12, 2, 1e-5)
    cfg = {"image_mean": [0, 0, 0], "image_std": [1, 1, 1]}
    return _initializers(spec, cfg, meta, graph, dict(W=6, T=24, D=8), theta)[0]


def test_declared_rotary_order_and_fallback():
    spec = contract("pixtral")
    values = rotary(spec, 10000)
    assert values == rotary(spec, **{"clip.rope.freq_base": 10000})
    assert values["y.positions"][:7] == [0] * 6 + [1]
    assert values["x.positions"][:7] == list(range(6)) + [0]
    assert values["x.frequencies"] == pytest.approx([0.1, 0.001])
    spec["position"]["axes"].reverse()
    assert rotary(spec, 10000)["x.frequencies"] == pytest.approx([1, 0.01])


@pytest.mark.parametrize("theta", [None, -1, 0, float("inf"), float("nan"), True])
def test_bad_rotary_base(theta):
    with pytest.raises(ValueError, match="rotary base"):
        rotary(contract("pixtral"), theta)


def test_rotary_metadata_conflict_and_duplicate_coordinate():
    spec = contract("pixtral")
    with pytest.raises(ValueError, match="conflicts"):
        rotary(spec, 1000, **{"clip.rope.freq_base": 10000})
    spec["position"]["axes"][0]["coordinate"] = "column"
    with pytest.raises(ValueError, match="coordinates"):
        rotary(spec, 10000)


@pytest.mark.parametrize(
    "change", [{"axes": [0, 2, 2, 1]}, {"reshape": [16, 3, 4, 4]}, {"source": [16, 2, 2, 3]}, {"typo": 1}]
)
def test_reject_invalid_patch_transform(change):
    rule = contract("pixtral")["layouts"]["v.patch_embd.weight"]
    info = SimpleNamespace(dims=(2, 2, 3, 16), ggml_type=1, offset=0)
    with pytest.raises(ValueError, match="tensor"):
        _source("patch", [16, 12], info, 0, {**rule, **change}, dict(C=16, P=2))


def test_alias_requires_identical_values():
    tensors = {
        f"v.blk.0.{key}.weight": SimpleNamespace(dims=(1,), ggml_type=0, offset=i * 4)
        for i, key in enumerate(("attn_norm", "ln1"))
    }
    aliases = contract("clip_hd")["aliases"]
    _aliases(io.BytesIO(bytes(8)), aliases, tensors, 0, 1, 1)
    with pytest.raises(ValueError, match="conflicting norm alias"):
        _aliases(io.BytesIO(bytes(7) + b"x"), aliases, tensors, 0, 1, 1)
