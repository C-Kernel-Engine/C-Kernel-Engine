"""Observe reset through public reads and bracket real decode with lifecycle calls."""
import ctypes as ct

import numpy as np
import pytest

from tests.test_v8_attention_leaf_replay import _reference


@pytest.mark.parametrize("provider", [
    "attention_flash_cleanup",
    "attention_flash_init",
    "ck_moe_q4k_reuse_stats_reset",
])
def test_lifecycle_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    calls, params, args = [], [], []

    def add(tag, name, inputs):
        call, values = _provider_call(tag, name, inputs, params)
        calls.append(call)
        args.extend(values)

    if provider.startswith("attention"):
        dims, inputs = {}, {}
        ref = _reference("attention_flash_decode", np.random.default_rng(177), dims, inputs)["out"]
        out = np.full(ref.shape, np.nan, "f4")
        bindings = {k: ("const float *", v) for k, v in inputs.items()}
        bindings.update({k: ("float" if k == "scale" else "int", v) for k, v in dims.items()})
        bindings["out"] = "float *", out
        add("init", "attention_flash_init", dict(max_context=("int", 9), max_heads=("int", 4),
                                                 max_head_dim=("int", 32)))
        add("decode", "attention_flash_decode", bindings)
        add("cleanup", "attention_flash_cleanup", {})
    else:
        # One valid row selects the portable fallback and increments its counter.
        hidden = np.ones(256, "f4")
        packed = np.zeros(256 * 292, "u1")
        workspace = np.zeros(65536, "u1")
        index = ct.c_int(0)
        out = np.full(256, np.nan, "f4")
        add("route", "moe_swiglu_expert_forward_q4k_q8_0_reuse", dict(
            hidden=("const float *", hidden), indices=("const int *", ct.byref(index)),
            routing_weights=("const float *", hidden),
            expert_gate=("const void *", packed.ctypes.data),
            expert_up=("const void *", packed.ctypes.data),
            expert_down=("const void *", packed.ctypes.data),
            output=("float *", out), rows=("int", 1), hidden_dim=("int", 256),
            intermediate_dim=("int", 256), n_experts=("int", 1), top_k=("int", 1),
            workspace=("void *", workspace.ctypes.data), workspace_bytes=("size_t", workspace.nbytes)))

        def read(tag):
            counters = {k: ct.c_uint64(123) for k in (
                "assignments", "distinct", "pack_calls", "packed_bytes", "reuse_calls", "fallbacks")}
            add(tag, "ck_moe_q4k_reuse_stats", {k: ("uint64_t *", ct.byref(v)) for k, v in counters.items()})
            return counters

        before = read("before")
        add("reset", provider, {})
        after = read("after")

    *_, run = compile_checked_provider_replay(
        tmp_path, dict(function="ck_lifecycle_leaf", params=params), calls, mode="decode" if provider.startswith("attention") else "prefill", provider_warnings="report")
    generated = (tmp_path / "generated.c").read_text()
    assert f"    {provider}(" in generated
    for _ in range(2):
        out.fill(np.nan)
        assert run(*args) == 0
        if provider.startswith("attention"):
            np.testing.assert_allclose(out, ref, atol=2e-6, rtol=2e-5)
        else:
            assert before["fallbacks"].value == 1
            assert all(v.value == 0 for v in after.values())
            np.testing.assert_array_equal(out, 0)
