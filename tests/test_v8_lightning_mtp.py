"""Exercise a complete small MTP graph and its indexed checkpoint import."""

import json

import numpy as np
import pytest

from tests.lightning_decode import compile_draft, load_weights
from version.v8.scripts.lightning_mtp_v8 import build_mtp

pytestmark = pytest.mark.filterwarnings("error:BRING-UP REDUCTION GAP:RuntimeWarning")


def geometry():
    return dict(
        model_type="nemotron_h",
        num_nextn_predict_layers=1,
        mtp_layers_block_type=["attention", "moe"],
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=64,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=False,
        mlp_hidden_act="relu2",
        layer_norm_epsilon=1e-5,
        routed_scaling_factor=2.5,
    )


@pytest.mark.parametrize(
    "override",
    [
        {"num_nextn_predict_layers": True},
        {"mtp_layers_block_type": ["moe", "attention"]},
        {"n_group": 4},
        {"num_key_value_heads": 3},
        {"norm_topk_prob": False},
        {"num_experts_per_tok": 9},
        {"routed_scaling_factor": float("nan")},
    ],
)
def test_reject_incompatible(override):
    with pytest.raises(ValueError):
        build_mtp(dict(geometry(), **override), 1)


@pytest.mark.parametrize("fp4", [False, True])
def test_packed_modelopt_projection(tmp_path, fp4):
    import torch
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
    from version.v8.scripts.modelopt_projection_v8 import projection

    config = {"quant_algo": "W4A16_NVFP4", "group_size": 16} if fp4 else {"quant_algo": "FP8"}
    with pytest.raises(ValueError, match="unsupported"):
        projection(2, 32, 4, dict(config, group_size=32))
    g = projection(2, 32, 8, config)
    scale = np.array([0.125], dtype="f4")
    if fp4:
        packed = np.arange(128, dtype="u1").reshape(8, 16) * 2 + 1
        scales = np.arange(16, dtype="u1").reshape(8, 2) * 7
        raw = np.concatenate([packed, scales], axis=1)
        levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype="f4")
        codes = np.stack([packed & 15, packed >> 4], axis=-1).reshape(8, 32)
        values = np.where(codes < 8, 1, -1) * levels[codes % 8]
        values *= torch.from_numpy(scales).view(torch.float8_e4m3fn).float().numpy().repeat(16, axis=1)
    else:
        raw = np.arange(256, dtype="u1").reshape(8, 32)
        raw[(raw & 127) == 127] = 0
        values = torch.from_numpy(raw).view(torch.float8_e4m3fn).float().numpy()
    scales = scale if fp4 else np.array([scale.item(), 1.0], dtype="f4")
    weights = {"output.weight": raw.reshape(-1).view("i1"), "output.scale": scales}
    fn, arena, view, _ = compile_checked_weight_graph(tmp_path, g.circuit, weights, g.weights)
    x = np.random.default_rng(97).normal(size=(2, 32)).astype("f4")
    x[0, :8] = [2**-10, 3 * 2**-10, -1.0625, 1.1875, 448, -512, 0, -2**-6]
    view("input")[:] = x
    assert fn(arena, len(arena)) == 0
    xt = torch.from_numpy(x)
    rounded = xt.bfloat16() if fp4 else xt.clamp(-448, 448).to(torch.float8_e4m3fn)
    expected = rounded.float().numpy().astype("f8") @ (values * scale).T
    np.testing.assert_array_equal(view("output"), expected.astype("f4"))
    saved = view("output").copy()
    view("input")[1, 0] = np.nan
    assert fn(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output"), saved)
    view("input")[:] = x
    layout = json.loads((tmp_path / "layout.json").read_text())
    offsets = {item["name"]: item["abs_offset"] for item in layout["memory"]["weights"]["entries"]}
    packed = np.ndarray(raw.shape, np.uint8, buffer=arena, offset=offsets["output.weight"])
    packed[0, 16 if fp4 else 0] = 127  # E4M3FN NaN in block scale or direct weight
    assert fn(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output"), saved)
    packed[:] = raw
    factors = np.ndarray(scales.shape, np.float32, buffer=arena, offset=offsets["output.scale"])
    factors[-1] = 0
    assert fn(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output"), saved)


def test_full_draft(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from tests.replay_lightning_mtp import replay

    c = geometry()
    _, _, schema = build_mtp(c, 3)
    generator = torch.Generator().manual_seed(1636)
    tensors = {}
    for name, (shape, _) in schema.items():
        data = torch.randn(shape, generator=generator) * 0.08
        if "norm.weight" in name:
            data += 1
        if not name.endswith("correction_bias"):
            data = data.bfloat16()
        if name.startswith("expert_"):
            for j, matrix in enumerate(data):
                tensors[f"mtp.layers.1.mixer.experts.{j}.{name[7:]}_proj.weight"] = matrix.clone()
        else:
            tensors[name] = data
    index = {name: "draft.safetensors" for name in tensors}
    st.save_file(tensors, tmp_path / "draft.safetensors")
    path = tmp_path / "model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": index}))
    weights = load_weights(tmp_path, schema)
    np.testing.assert_array_equal(
        weights["expert_up"][7],
        tensors["mtp.layers.1.mixer.experts.7.up_proj.weight"].view(torch.uint16).numpy(),
    )
    hidden = torch.randn((3, 64), generator=generator)
    target = np.zeros((3, c["vocab_size"]), dtype=np.float32)
    target[:, 12] = 1
    result = replay(tmp_path, c, weights, [1, 5, 7], hidden, target_logits=target)
    assert len(result["prefix_checks"]) == 3
    for check in result["prefix_checks"]:
        assert check["target_id"] == 12
        assert check["accepted"] == (check["proposal"] == 12)
    folder = tmp_path / "repeat"
    folder.mkdir()
    propose, view = compile_draft(folder, c, 3, weights)
    first = propose([1, 5, 7], hidden.numpy())
    logits = view("draft_logits").copy()
    propose([1, 5, 9], hidden.numpy())
    np.testing.assert_array_equal(view("draft_logits")[:2], logits[:2])
    assert first == propose([1, 5, 7], hidden.numpy())
    with pytest.raises(ValueError, match="token IDs"):
        propose([1, 5, 128], hidden.numpy())
    with pytest.raises(ValueError, match="target states"):
        propose([1, 5, 7], hidden[:1].numpy())
    del index["mtp.layers.0.enorm.weight"]
    path.write_text(json.dumps({"weight_map": index}))
    with pytest.raises(ValueError, match="incomplete"):
        load_weights(tmp_path, schema)


def test_draft_adapter_preserves_frozen_output(tmp_path):
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
    from version.v8.scripts.lightning_mtp_v8 import adapter_projection

    with pytest.raises(ValueError, match="adapter dimensions"):
        adapter_projection(33, 8, 3, 5)
    rng = np.random.default_rng(88)
    graph = adapter_projection(3, 8, 3, 5)
    weights = {k: rng.normal(size=shape).astype("f4") for k, (shape, _) in graph.weights.items()}
    fn, arena, view, _ = compile_checked_weight_graph(tmp_path, graph.circuit, weights, graph.weights)
    base = rng.normal(size=(3, 5)).astype("f4")
    view("frozen")[:] = base
    for value in (1, 0):
        x = rng.normal(size=(3, 8)).astype("f4") * value
        view("input")[:] = x
        assert fn(arena, len(arena)) == 0
        delta = x.astype("f8") @ weights["down.weight"].T @ weights["delta.weight"].T
        np.testing.assert_allclose(view("draft"), base + delta, atol=2e-6, rtol=1e-6)
        np.testing.assert_array_equal(view("frozen"), base)


def test_solospec_pending_and_draft_rows():
    from tests.replay_lightning_solospec import draft_width

    schedule = dict(litetree_enabled=True, litetree_num_drafts=7,
                    moe_shared_row_weights=[0, 10, 8, 7, 6, 5, 4, 3], block_size=32)
    assert draft_width(schedule) == 8
    for change in ({"litetree_num_drafts": 8}, {"block_size": 7}, {"litetree_enabled": False}):
        with pytest.raises(ValueError, match="draft width"):
            draft_width(dict(schedule, **change))


def test_projection_lane_order(tmp_path):
    """Pair verification must share weight loads without regrouping either dot."""
    import ctypes as ct
    from pathlib import Path
    import subprocess

    root = Path(__file__).resolve().parents[1]
    lib = tmp_path / "projection.so"
    subprocess.run([
        "cc", "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-I", root / "include",
        root / "src/kernels/linear_rows_bf16_lanes_checked.c", root / "src/ck_threadpool.c",
        root / "src/ckernel_strict.c", "-pthread", "-lm", "-o", lib,
    ], check=True)
    project = ct.CDLL(str(lib)).linear_rows_bf16_lanes_checked_f32
    ptr, size = ct.c_void_p, ct.c_size_t
    project.argtypes = [ptr, size, ptr, size, ptr, size, size, size, size, ptr, size]
    project.restype = ct.c_int
    # A sequential sum loses the small term. Lane zero cancels before lane one
    # is merged. The ninth element also exercises the non-vector tail.
    x = np.zeros((3, 9), dtype=np.float32)
    x[:, 0], x[:, 1], x[:, 8] = 2.0**60, [1, -2, 3], -(2.0**60)
    weights = np.full((2, 9), 0x3f80, dtype=np.uint16)
    weights[1, 1] = 0x4000
    for rows in (1, 2, 3):
        out = np.empty((rows, 2), dtype=np.float32)
        work = np.empty_like(out)
        assert project(x.ctypes.data, x[:rows].size, weights.ctypes.data, weights.nbytes,
                       out.ctypes.data, out.size, rows, 9, 2, work.ctypes.data, work.size) == 0
        np.testing.assert_array_equal(out, x[:rows, 1:2] * [1, 2])
