"""Class-token and HD projection boundaries through generated checked C."""

import math

import numpy as np
import pytest

from version.v8.scripts.build_clip_hd_v8 import single_crop
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph, dense_f32_loader


def test_clip_grid(tmp_path):
    graph = single_crop(8, 2, 32, 4, 64, 1, 32)
    rng = np.random.default_rng(1289)
    weights = {}
    sources = {}
    constants = {}
    path = tmp_path / "panels"
    with path.open("wb") as out:
        for key, (shape, _) in graph.weights.items():
            if len(shape) == 4:
                n, halves, inputs, lanes = shape
                values = rng.normal(0, 0.09, (n * halves * lanes, inputs)).astype("<f2")
                sources[key] = (out.tell(), "<f2", (n, halves, lanes, inputs), (0, 1, 3, 2))
                out.write(values.tobytes())
            else:
                values = rng.normal(0, 0.15, shape).astype("f")
                if key == "quick_gelu.scale":
                    values.fill(1.702)
                constants[key] = values
            weights[key] = values.astype("d")
    fn, arena, view, loaded = compile_checked_weight_graph(
        tmp_path,
        graph.circuit,
        None,
        graph.weights,
        weight_loader=dense_f32_loader(path, graph.weights, constants, sources),
    )
    x = rng.normal(size=(64, 3)).astype("f")
    view("input")[:] = x
    assert fn(arena, len(arena)) == 0
    assert loaded is not None

    def norm(a, key):
        y = (a - a.mean(axis=1, keepdims=True)) / np.sqrt(a.var(axis=1, keepdims=True) + 1e-5)
        return y * weights[key + ".weight"] + weights[key + ".bias"]

    def proj(a, key):
        return a @ weights[key + ".weight"].T + weights[key + ".bias"]

    def pack(a):
        return a.reshape(2, 2, 2, 2, 32).transpose(0, 2, 1, 3, 4).reshape(2, 2, 128)

    pixels = proj(x, "rgb").reshape(8, 8, 3)
    windows = np.array([pixels[i : i + 2, j : j + 2].ravel() for i in range(0, 8, 2) for j in range(0, 8, 2)])
    patches = windows @ weights["v.patch_embd.weight"].T
    tokens = np.vstack([weights["v.class_embd"], patches])
    pre = norm(tokens + weights["v.position_embd.weight"].reshape(17, 32), "v.pre_ln")
    k = "v.blk.0."
    u = norm(pre, k + "ln1")
    q, key, v = [proj(u, k + "attn_" + r).reshape(17, 4, 8).transpose(1, 0, 2) for r in "qkv"]
    a = np.exp(q @ key.transpose(0, 2, 1) / math.sqrt(8))
    context = (a / a.sum(axis=2, keepdims=True) @ v).transpose(1, 0, 2).reshape(17, 32)
    skip = pre + proj(context, k + "attn_out")
    fc = proj(norm(skip, k + "ln2"), k + "ffn_down")
    features = skip + proj(fc / (1 + np.exp(-1.702 * fc)), k + "ffn_up")
    local = np.concatenate((pack(features[1:]), np.tile(weights["v.sub_gn"], (2, 1, 1))), axis=1).reshape(
        6, 128
    )
    combined = np.vstack((local, weights["v.glb_gn"], local))
    h = proj(combined, "mm.0")
    expected = proj(h * (1 + np.vectorize(math.erf)(h / math.sqrt(2))) * 0.5, "mm.2")
    np.testing.assert_allclose(view("output"), expected, atol=1e-5, rtol=1e-5)


def test_clip_grid_reject_partial_crop():
    with pytest.raises(ValueError):
        single_crop(337)


@pytest.mark.parametrize("markers", [None, ["<|user|>"], "<|placeholder1|>", ["<|placeholder1|>"] * 2])
def test_hd_rejects_incompatible_chat_before_loading_projector(tmp_path, markers):
    import json
    from version.v8.scripts.build_clip_hd_v8 import export_encoder

    cfg = {"model_type": "phi3", "hidden_size": 3072, "chat_contract": {"template_markers": markers}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="HD image placeholder"):
        export_encoder(tmp_path / "enc", tmp_path / "absent.gguf", tmp_path, "portable")
