"""Execute real AArch64 NEON instructions via the checked cross replay target."""
import numpy as np
import pytest

from tests.test_v8_packing_leaf_replay import _q8
from tests.test_v8_quantized_leaf_replay import _activations, _weights


@pytest.mark.parametrize("provider", [
    "quantize_row_q8_k_neon",
    "vec_dot_q5_0_q8_0_neon",
    "vec_dot_q5_0_q8_0_neon_sdot",
    "quantize_row_q8_1_neon",
    "vec_dot_q8_0_q8_0_neon",
])
def test_neon_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.cross_provider_replay_v8 import replay_aarch64

    rng = np.random.default_rng(871)
    k = 512
    if provider.startswith("quantize"):
        x = (rng.integers(-120, 121, k) / 256).astype("<f4")
        if "q8_1" in provider:
            x[::32] = 127/256
            codes = (x.reshape(-1, 32) * 256).astype("i1")
            scale = np.full((len(codes), 1), 1/256, dtype="<f2")
            sums = (codes.sum(axis=1, keepdims=True) / 256).astype("<f2")
            expected = np.column_stack([scale.view("u1"), sums.view("u1"), codes.view("u1")])
        else:
            x[256:] = 0
            expected = _q8(x)
        inputs = dict(x=("const float *", x.tobytes()), k=("int", k),
                      vy=("void *", b"\xff"*expected.nbytes))
    else:
        raw, weights = _weights(rng, "q5_0" if "q5" in provider else "q8_0", k//32)
        packed, x = _activations(rng, "q8_0", 1, k)
        expected = weights.astype("f8").ravel() @ x.ravel()
        inputs = dict(vx=("const void *", raw.tobytes()), vy=("const void *", packed.tobytes()),
                      n=("int", k), s=("float *", b"\xff"*4))
    params = []
    call, args = _provider_call("arm", provider, inputs, params)
    result = replay_aarch64(tmp_path, dict(function="ck_neon_leaf", params=params), call,
                            {p["name"]: a for p, a in zip(params, args)})
    if provider.startswith("quantize"):
        np.testing.assert_array_equal(np.frombuffer(result, "u1"), expected.ravel())
    else:
        np.testing.assert_allclose(np.frombuffer(result, "<f4"), expected, atol=1e-6, rtol=1e-5)
