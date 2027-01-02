"""Kimi-VL A3B full KV-A projection and split, using publisher GGUF ranges.

Fetch bytes [offset, offset + nbytes) at the immutable revision. Save each
range as CK_KIMI_KV_DIR/<sha256>. No network access during the test.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_q3_k_projection import ggml_decode as ggml_decode
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.packed_attention_inputs_v8 import kimi_vl_kv_a

REPO = "mradermacher/Kimi-VL-A3B-Instruct-i1-GGUF"
REVISION = "e54dd1379f76c64d734756aca9574a1a5d1bea60"
# Kimi-VL-A3B-Instruct.i1-{dtype}.gguf, contiguous KV-A, KV norm and input norm.
OFFSET = 348323104
PROJECTIONS = {
    "IQ1_S": (230400, "33c4b4ade21b5b829308a0d34a7472806385c90127d5bce22fb74ff2482d615a"),
    "IQ2_XXS": (304128, "5aaf16a653e26fc761ae6e295e5062c7142515d439465ca2cc7b02f500142348"),
}
NORMS = {
    "blk.0.attn_kv_a_norm.weight": (2048, "7f8ec2e91bde9f718550c01ce212521b42af566f35c148c0fd405bce7124f691"),
    "blk.0.attn_norm.weight": (8192, "4f47dd5508d979b264b95128649bafbc306b0f9fd19ebde705cc1507de73d8ba"),
}


def test_reject_unsupported_kv_a():
    for rows, dtype in ((0, "IQ1_S"), (True, "IQ2_XXS"), (1, "Q8_0")):
        with pytest.raises(ValueError):
            kimi_vl_kv_a(rows, dtype)


@pytest.mark.parametrize("dtype", PROJECTIONS)
def test_publisher_kv_a(tmp_path, dtype, request):
    if not os.getenv("CK_KIMI_KV_DIR"):
        pytest.skip("set CK_KIMI_KV_DIR and CK_Q3_K_GGML_BASE for Kimi-VL GGUF replay")
    if not os.getenv("CK_Q3_K_GGML_BASE"):
        pytest.fail("pinned GGML reference library required")
    decode = request.getfixturevalue("ggml_decode")
    projection = "blk.0.attn_kv_a_mqa.weight"
    weights = {}
    for name, (nbytes, digest) in {projection: PROJECTIONS[dtype], **NORMS}.items():
        raw = (Path(os.environ["CK_KIMI_KV_DIR"]) / digest).read_bytes()
        assert len(raw) == nbytes and hashlib.sha256(raw).hexdigest() == digest
        weights[name] = np.frombuffer(raw, np.uint8 if name == projection else "<f4")
    g = kimi_vl_kv_a(4, dtype)
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, g.circuit, weights, g.weights)
    x = np.random.default_rng(515).normal(0, .3, (4, 2048)).astype(np.float32)
    view("input")[:] = x
    assert run(arena, len(arena)) == 0

    def norm(values, gamma):
        values = values.astype(np.float64)
        return (values / np.sqrt(np.mean(values**2, axis=1, keepdims=True) + 1e-5) * gamma)

    dense = decode(weights[projection], (576, 2048), dtype.lower())
    expected = norm(x, weights["blk.0.attn_norm.weight"]) @ dense.T
    latent = norm(expected[:, :512], weights["blk.0.attn_kv_a_norm.weight"])
    np.testing.assert_allclose(view("kv_a"), expected, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(view("latent_kv"), latent, atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(view("rotary_key"), view("kv_a")[:, 512:])
    print(dtype, "KV-A max error", np.max(abs(view("kv_a") - expected)),
          "normalized latent max error", np.max(abs(view("latent_kv") - latent)))
