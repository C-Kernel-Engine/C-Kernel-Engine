"""Compare grouped and chunked DeltaNet with sequential state updates."""
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_dense_leaf_replay import _rounded


def _reference(name, rng, dims, given):
    def data(key, *shape):
        given[key] = (rng.integers(-7, 8, shape) / 16).astype("f4")
        return given[key].astype("f8")

    h, groups, width = 4, 2, 16
    dims.update(num_heads=h, group_count=groups, state_dim=width, norm_eps=1e-6,
                head_begin=1, head_end=3, head=2, rows=67)
    chunk = "chunk64" in name
    rows = dims["rows"] if chunk or "prefill" in name else 1
    debug = "pytorch" in name
    gate = np.exp(data("g", rows, h))
    beta = 1 / (1 + np.exp(-data("beta", rows, h)))
    if debug:
        beta = _rounded(beta.astype("f4"))
        if "gate_values" in name:
            return dict(gate_values=gate.ravel(), beta_values=beta.ravel())
    # Chunked and PyTorch APIs use [key, value]. AVX2 decode stores its transpose.
    transpose = not (debug or chunk)
    state = data("state_in", h, width, width)
    if transpose:
        state = state.swapaxes(-1, -2)
    q = data("q", rows, groups, width)
    k = data("k", rows, groups, width)
    v = data("v", rows, h, width)
    index = np.arange(h) // 2 if debug else np.arange(h) % groups
    result = {}
    out = np.empty_like(v)
    for row in range(rows):
        key = k[row, index]
        prior = state * gate[row, :, None, None]
        memory = np.einsum("hi,hij->hj", key, prior)
        delta = (v[row] - memory) * beta[row, :, None]
        state = prior + key[..., None] * delta[:, None]
        out[row] = np.einsum("hi,hij->hj", q[row, index], state) / np.sqrt(width)
        if debug:
            if name.endswith("_debug"):
                result.update(decayed_state=prior, memory=memory, delta=delta)
            if "prefill" not in name:
                out[row] = _rounded(out[row].astype("f4"))
    if "head_range" in name or "chunk64_head" in name:
        untouched = [0, 3] if "head_range" in name else [0, 1, 3]
        out[:, untouched] = np.nan
        state[untouched] = np.nan
    result.update(state_out=state.swapaxes(-1, -2) if transpose else state,
                  out=out[0] if rows == 1 else out)
    return result


@pytest.mark.parametrize("provider", [
    "gated_deltanet_llama_avx2_forward",
    "gated_deltanet_llama_avx2_prefill_forward",
    "gated_deltanet_pytorch_grouped_bf16_forward",
    "gated_deltanet_pytorch_grouped_bf16_prefill_forward",
    "gated_deltanet_llama_avx2_forward_native",
    "gated_deltanet_llama_avx2_forward_head_range",
    "gated_deltanet_llama_avx2_prefill_forward_native",
    "gated_deltanet_llama_chunk64_head_forward",
    "gated_deltanet_llama_chunk64_prefill_forward",
    "gated_deltanet_pytorch_gate_values_debug",
    "gated_deltanet_pytorch_grouped_bf16_forward_debug",
])
def test_delta_leaf(tmp_path, provider, monkeypatch):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    if "pytorch" in name:
        from tests.v8_provider_helpers import require_mkl_symbols
        require_mkl_symbols(monkeypatch, "vsExp")
    given, dims = {}, {}
    expected = _reference(name, np.random.default_rng(1931), dims, given)
    bindings, storage = {}, {}
    for param in spec["call_abi"]["params"]:
        key = param["name"]
        if "cast" not in param:
            bindings[key] = ("float" if key == "norm_eps" else "int", dims[key])
            continue
        typ = param["cast"]
        if key in given:
            array = given[key]
        else:
            array = np.full(expected[key].shape, np.nan, dtype="f4")
        storage[key] = array
        bindings[key] = (typ, array)
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_delta_leaf", "params": params}, [call],
        mode=spec.get("selection", {}).get("phases", ["prefill"])[0], provider_warnings="report",
        target_isa="avx2_fma" if "llama" in name else "portable")
    assert run(*args) == 0
    # Chunked triangular solves and sequential recurrence round differently over 67 steps.
    atol = 3e-6 if "chunk64" in name or "prefill" in name else 1e-6
    for key, reference in expected.items():
        if key == "out" and "pytorch" in name and "prefill" in name:
            # Bound FP32 recurrence error before BF16 rounding. One rounding
            # boundary can separate two otherwise equivalent 67-step results.
            actual = storage[key]
            np.testing.assert_array_equal(actual, _rounded(actual))
            margin = atol + 1e-5 * np.abs(reference)
            assert np.all(actual >= _rounded((reference - margin).astype("f4")))
            assert np.all(actual <= _rounded((reference + margin).astype("f4")))
        else:
            np.testing.assert_allclose(storage[key], reference, atol=atol, rtol=1e-5, equal_nan=True)
