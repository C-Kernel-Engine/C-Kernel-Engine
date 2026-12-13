"""Cloudflare/clef-2 0fe0dd34. Layout patterns are collapsed from 33 shard headers."""

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_safetensors_to_bump import _load_converter

FIXTURE = Path(__file__).parent / "fixtures/decision/clef2"


def text_headers(c, config):
    patterns = json.loads((FIXTURE / "text-layout.json").read_text())
    headers = {}
    for key, (dtype, *shape) in patterns.items():
        for i, kind in enumerate(config["text_config"]["layer_types"]):
            if "{layer}" not in key and i:
                continue
            if ".ple." in key and i != 1:
                continue
            if ".self_attn." in key and kind != "full_attention":
                continue
            if ".linear_attn." in key and kind != "linear_attention":
                continue
            for j in range(128 if "{part}" in key else 1):
                name = key.format(layer=i, part=j)
                headers[name] = c.HeaderTensor(name, dtype, shape, Path("model.safetensors"))
    return headers


def test_released_text_import():
    c = _load_converter()
    hf = json.loads((FIXTURE / "config.json").read_text())
    headers = text_headers(c, hf)
    arch = c._infer_arch(hf)
    assert arch == "qwen4_exp"
    cfg = c._build_config(FIXTURE, arch, None, headers)
    assert cfg["source_model_type"] == "qwen4_moe_text"
    assert cfg["layer_kinds"] == (["recurrent"] * 3 + ["sparse_attention"]) * 10
    assert cfg["ple_owner_layers"] == [1]
    assert cfg["rope_theta"] == 10000000
    refs = c._refs_for_arch(arch, cfg, headers)
    audit = c._build_source_audit(arch, headers, refs)
    assert audit["verdict"] == "pass"
    assert len(headers) == audit["consumed_source_count"] == 1102
    assert len(refs) == len({r.ck_name for r in refs}) == 975
    assert sum(c._entry_size_from_header(r, headers, "preserve")[1] for r in refs) == 111039501080
    table = next(r for r in refs if r.ck_name == "layer.1.ple_ngram_embedding")
    assert table.shape == (160003584, 128)
    assert all(n.endswith(f"shard_{i}.weight") for i, n in enumerate(table.source_names))


@pytest.mark.parametrize("defect", ["transpose", "dtype", "missing", "gap", "schedule", "topk", "rope"])
def test_reject_incompatible_moe(tmp_path, defect):
    c = _load_converter()
    hf = json.loads((FIXTURE / "config.json").read_text())
    text = hf["text_config"]
    headers = text_headers(c, hf)
    root = "model.language_model.layers."
    if defect == "transpose":
        headers[root + "0.mlp.experts.down_proj"].shape = [256, 512, 2048]
    if defect == "dtype":
        headers[root + "1.ple.ple_embedding.layer_multipliers"].dtype = "BF16"
    if defect == "missing":
        del headers[root + "1.ple.key_proj.weight"]
    if defect == "gap":
        key = root + "1.ple.ple_embedding.ngram_embedding.shard_"
        headers[key + "128.weight"] = headers.pop(key + "3.weight")
    if defect == "schedule":
        text["layer_types"][3] = "linear_attention"
    if defect == "topk":
        text["num_experts_per_tok"] = 257
    if defect == "rope":
        text["rope_parameters"]["rope_theta"] = 10000
    (tmp_path / "config.json").write_text(json.dumps(hf))
    with pytest.raises(SystemExit, match="PLE|layout|MoE"):
        c._build_config(tmp_path, c._infer_arch(hf), None, headers)


def test_released_weight_conversion():
    torch = pytest.importorskip("torch")
    path = os.environ.get("CKE_CLEF2_CHECKPOINT")
    if not path:
        pytest.skip("set CKE_CLEF2_CHECKPOINT for released shard checks")
    path = Path(path)
    c = _load_converter()
    headers = c._load_safetensors_headers(path)
    cfg = c._build_config(path, "qwen4_exp", None, headers)
    refs = {r.ck_name: r for r in c._qwen4_exp_text_refs(cfg, headers)}
    for name in ("layer.0.moe_router", "layer.0.ssm_a", "layer.0.ssm_norm",
                 "layer.0.attn_hyper.norm", "layer.3.index_k_norm"):
        ref = refs[name]
        buf = io.BytesIO()
        info = c._write_ref(c.HashingWriter(buf), path, headers, ref, "preserve", "qwen4_exp")
        assert info == c._entry_size_from_header(ref, headers, "preserve")
        tensor = c._load_tensor(path, headers, ref.source_names[0])
        hashes = json.loads((FIXTURE / "backbone-samples.json").read_text())
        assert hashlib.sha256(tensor.view(torch.uint8).numpy()).hexdigest() == hashes[ref.source_names[0]]
        raw = tensor.float().numpy()
        assert np.isfinite(raw).all() and np.any(raw)
        if name == "layer.0.moe_router":
            assert info[0] == "bf16"
            actual = (np.frombuffer(buf.getvalue(), "<u2").astype("<u4") << 16).view("<f4")
            np.testing.assert_array_equal(actual, raw.ravel())
        else:
            assert info[0] == "fp32"
            if name.endswith("ssm_a"):
                raw = -np.exp(raw)
            elif not name.endswith("ssm_norm"):
                raw = raw + 1
            np.testing.assert_allclose(np.frombuffer(buf.getvalue(), "<f4"), raw.ravel(), rtol=2e-7)


def test_native_router_gradients():
    """Exercise the FP32 training kernels on a released gate or a seeded substitute."""
    import ctypes as ct

    torch = pytest.importorskip("torch")
    engine = Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"
    if not engine.exists():
        pytest.skip("build the native engine first")
    lib = ct.CDLL(str(engine))
    fp = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    integer = ct.c_int
    project = lib.gemm_blocked_serial_train_parallel_dispatch
    project.argtypes = [fp, fp, ct.c_void_p, fp, integer, integer, integer]
    route = lib.topk_batched_f32
    route.argtypes = [fp, integer, integer, integer, ip, fp]
    backward = lib.topk_softmax_backward_f32
    backward.argtypes = [ip, fp, fp, fp, integer, integer, integer]
    linear = lib.gemm_backward_f32_train_parallel_dispatch
    linear.argtypes = [fp, fp, fp, fp, fp, fp, integer, integer, integer, integer]
    for fn in (project, route, backward, linear):
        fn.restype = None

    text = json.loads((FIXTURE / "config.json").read_text())["text_config"]
    t, h = 6, text["hidden_size"]
    e, k = text["num_experts"], text["num_experts_per_tok"]
    rng = np.random.default_rng(611)
    x = rng.normal(0, 0.1, (t, h)).astype("f")
    upstream = rng.normal(size=(t, k)).astype("f")
    path = os.environ.get("CKE_CLEF2_CHECKPOINT")
    if path:
        c = _load_converter()
        path = Path(path)
        headers = c._load_safetensors_headers(path)
        cfg = c._build_config(path, "qwen4_exp", None, headers)
        ref = next(r for r in c._qwen4_exp_text_refs(cfg, headers) if r.ck_name == "layer.0.moe_router")
        w = c._load_tensor(path, headers, ref.source_names[0]).float().numpy()
    else:
        w = rng.normal(0, 0.1, (e, h)).astype("f")
    assert w.shape == (e, h) and w.flags.c_contiguous
    scores = np.empty((t, e), "f")
    ids, weights = np.empty((t, k), "i4"), np.empty((t, k), "f")
    ds, dx, dw = np.zeros_like(scores), np.zeros_like(x), np.zeros_like(w)
    project(x, w, None, scores, t, e, h)
    route(scores, t, e, k, ids, weights)
    backward(ids, weights, upstream, ds, t, e, k)
    linear(ds, x, w, dx, dw, np.zeros(e, "f"), t, h, e, 2)

    tx, tw = (torch.tensor(a, requires_grad=True) for a in (x, w))
    logits = tx @ tw.T
    logits.retain_grad()
    values, expected_ids = logits.topk(k, dim=-1)
    expected = values.softmax(dim=-1)
    expected.backward(torch.from_numpy(upstream))
    np.testing.assert_array_equal(ids, expected_ids.numpy())
    for actual, reference in [(scores, logits), (weights, expected), (ds, logits.grad),
                              (dx, tx.grad), (dw, tw.grad)]:
        np.testing.assert_allclose(actual, reference.detach().numpy(), atol=3e-6, rtol=3e-5)
    assert np.count_nonzero(ds) == t * k
