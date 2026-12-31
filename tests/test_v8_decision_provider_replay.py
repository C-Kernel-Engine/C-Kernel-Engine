"""Portable generated C replay for the decision providers."""

import copy
import ctypes as C
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tests.test_v8_safetensors_to_bump import _convert_small_qwen35
from tests.test_v8_decision_block_attention import bf16, widen
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay
from version.v8.scripts.codegen_checked_calls_v8 import CheckedCallCodegenError, emit_checked_calls


MAPS = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps"


def _provider_call(tag, kernel_id, inputs, parameters):
    kernel = json.loads((MAPS / f"{kernel_id}.json").read_text())
    if not kernel.get("impl") and kernel.get("signature"):
        from scripts.check_kernel_representation import implementation
        kernel["impl"] = implementation(kernel)
    abi = kernel["call_abi"]
    args = []
    values = []
    dimensions = {}
    for arg in abi["params"]:
        name = f"{tag}_{arg['name']}"
        c_type, value = inputs[arg["name"]]
        source = arg["source"]
        if source.startswith("const:"):
            assert str(value) == source.removeprefix("const:")
            args.append({"name": arg["name"], "source": source, "expr": str(value)})
            continue
        if source in dimensions:
            expr, bound_value = dimensions[source]
            assert bound_value == value
            args.append({"name": arg["name"], "source": source, "expr": expr})
            continue
        if source.startswith("dim:"):
            dimensions[source] = name, value
        parameters.append({"c_type": c_type, "name": name})
        args.append({"name": arg["name"], "source": arg["source"], "expr": name})
        if isinstance(value, np.ndarray):
            dtype = {"float": C.c_float, "int32_t": C.c_int32, "uint16_t": C.c_uint16}
            base = c_type.removeprefix("const ").removesuffix("*").strip()
            value = value.ctypes.data_as(C.POINTER(dtype[base]))
        values.append(value)
    return {"template_op_id": tag, "function": kernel["impl"]["function"],
            "call_abi": {"kernel_id": kernel_id, "source_file": f"{kernel_id}.json"},
            "args": args, "returns_status": kernel["impl"]["c_declaration"].startswith("int ")}, values


def _resolve_checkpoint_providers(tmp_path):
    # Use the model import and lowering entry points before replaying borrowed
    # buffers. A hand-selected provider that the compiler never calls cannot pass.
    out = _convert_small_qwen35(tmp_path, "qwen3_5", "model.language_model", overrides={
        "attention": {"full_attention": "block_bidirectional", "linear_attention": "causal"},
        "readout": "slot_lm", "n_slots": 3,
    })
    subprocess.run([sys.executable, str(MAPS.parent / "scripts/build_ir_v8.py"),
                    "--manifest", str(out / "weights_manifest.json"), "--mode", "prefill",
                    "--context-len", "8", "--output", str(out / "ir.json"),
                    "--layout-output", str(out / "layout.json"),
                    "--lowered-output", str(out / "lower.json"),
                    "--call-output", str(out / "calls.json")], check=True)
    calls = json.loads((out / "calls.json").read_text())["operations"]
    selected = {}
    for operation in ("attn", "recurrent_dt_gate", "decision_slot_readout"):
        matches = [op for op in calls if op["op"] == operation]
        assert matches, f"checkpoint lowering lost {operation}"
        ids = {op["call_abi"]["kernel_id"] for op in matches}
        assert len(ids) == 1, f"inconsistent providers for {operation}"
        for op in matches:
            assert op["resolved_contract"]["kernel_id"] == op["call_abi"]["kernel_id"]
            assert op["resolved_contract"]["function"] == op["function"]
        selected[operation] = ids.pop()
    assert calls[-1]["entry_scope"] == "decision_block"
    return selected


def test_generated_decision_providers(tmp_path):
    rng = np.random.default_rng(721)
    heads, kv_heads, rows, past, capacity, width, stride = 4, 2, 3, 2, 7, 8, 8
    q = rng.normal(size=(heads, rows, stride)).astype("f4")
    k = bf16(rng.normal(size=(kv_heads, capacity, stride)).astype("f4"))
    v = bf16(rng.normal(size=(kv_heads, capacity, stride)).astype("f4"))
    k[:, past + rows:] = 0x7fc0
    v[:, past + rows:] = 0x7fc0
    out = np.empty_like(q)
    alpha = rng.normal(size=(rows, heads)).astype("f4")
    bias = np.linspace(-0.3, 0.5, heads, dtype="f4")
    decay = np.linspace(-1.2, -0.1, heads, dtype="f4")
    gates = np.empty_like(alpha)
    recurrent_q, recurrent_k, recurrent_v = rng.normal(
        scale=.2, size=(3, rows, heads, width)).astype("f4")
    beta = rng.normal(size=(rows, heads)).astype("f4")
    initial = rng.normal(scale=.1, size=(heads, width, width)).astype("f4")
    final = np.empty_like(initial)
    recurrent_out = np.empty_like(recurrent_q)
    table = bf16(rng.normal(size=(9, width)).astype("f4"))
    slots = np.array([6, 1, 8], dtype="i4")
    logits = np.empty(3, dtype="f4")
    probs = np.empty_like(logits)

    providers = _resolve_checkpoint_providers(tmp_path)
    params = []
    attention, attn = _provider_call(
        "attention", providers["attn"],
        dict(q=("const float *", q), k_cache=("const uint16_t *", k),
             v_cache=("const uint16_t *", v), output=("float *", out),
             num_heads=("int", heads), num_kv_heads=("int", kv_heads),
             q_tokens=("int", rows), past_tokens=("int", past),
             cache_capacity=("int", capacity), head_dim=("int", width),
             aligned_head_dim=("int", stride)), params)
    gate, dt = _provider_call(
        "decay", providers["recurrent_dt_gate"],
        dict(alpha=("const float *", alpha), dt_bias=("const float *", bias),
             a=("const float *", decay), gate=("float *", gates),
             rows=("int", rows), num_heads=("int", heads), state_dim=("int", 1)), params)
    recurrence, state = _provider_call(
        "recurrence", "gated_deltanet_prefill_forward",
        dict(q=("const float *", recurrent_q), k=("const float *", recurrent_k),
             v=("const float *", recurrent_v), g=("const float *", gates),
             beta=("const float *", beta), state_in=("const float *", initial),
             state_out=("float *", final), out=("float *", recurrent_out),
             rows=("int", rows), num_heads=("int", heads), state_dim=("int", width),
             norm_eps=("float", C.c_float(1e-6))), params)
    score, readout = _provider_call(
        "score", providers["decision_slot_readout"],
        dict(features=("const float *", out[-1, -1, :width]), head=("const uint16_t *", table),
             width=("int", width), vocab=("int", len(table)), slots=("const int32_t *", slots),
             count=("int", len(slots)), capacity=("int", len(slots)), logits=("float *", logits),
             probabilities=("float *", probs)), params)
    _, _, _, _, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_decision_providers", "params": params},
        [attention, gate, recurrence, score], provider_warnings="report")

    # A replay must preserve constants, repeated dimensions and status handling
    # from the provider ABI even when its inputs come from caller-owned buffers.
    canonical = json.loads((tmp_path / "call.json").read_text())
    for op_index, arg_name, expr, message in (
        (1, "state_dim", "decay_rows", "changes constant"),
        (0, "aligned_head_dim", "attention_num_heads", "inconsistent bindings"),
    ):
        changed = copy.deepcopy(canonical)
        args = changed["operations"][op_index]["args"]
        next(a for a in args if a["name"] == arg_name)["expr"] = expr
        with pytest.raises(CheckedCallCodegenError, match=message):
            emit_checked_calls(changed, MAPS.parents[2], provider_replay=True)
    changed = copy.deepcopy(canonical)
    del changed["operations"][0]["returns_status"]
    with pytest.raises(CheckedCallCodegenError, match="checked provider status"):
        emit_checked_calls(changed, MAPS.parents[2], provider_replay=True)

    for prefix in (0, past):
        attn[7] = prefix
        k_ref = np.repeat(widen(k[:, :prefix + rows, :width]), heads // kv_heads, axis=0)
        v_ref = np.repeat(widen(v[:, :prefix + rows, :width]), heads // kv_heads, axis=0)
        scores = q[:, :, :width] @ k_ref.transpose(0, 2, 1) / np.sqrt(width)
        exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
        expected = widen(bf16(((exp / exp.sum(axis=-1, keepdims=True)) @ v_ref).astype("f4")))
        assert run(*attn, *dt, *state, *readout) == 0
        np.testing.assert_allclose(out[:, :, :width], expected, atol=.004, rtol=.004)
        assert np.all(out[:, :, width:] == 0)
        np.testing.assert_allclose(gates, np.logaddexp(0, alpha + bias) * decay, rtol=3e-7)
        expected_state = initial.copy()
        expected_recurrent = []
        for token in range(rows):
            expected_state *= np.exp(gates[token])[:, None, None]
            prediction = np.einsum("hi,hij->hj", recurrent_k[token], expected_state)
            delta = (recurrent_v[token] - prediction) / (1 + np.exp(-beta[token, :, None]))
            expected_state += recurrent_k[token, :, :, None] * delta[:, None, :]
            expected_recurrent.append(
                np.einsum("hi,hij->hj", recurrent_q[token], expected_state) / np.sqrt(width))
        np.testing.assert_allclose(recurrent_out, expected_recurrent, atol=1e-7, rtol=1e-6)
        np.testing.assert_allclose(final, expected_state, atol=1e-7, rtol=1e-6)
        expected_logits = widen(table[slots]) @ out[-1, -1, :width]
        expected_probs = np.exp(expected_logits - expected_logits.max())
        expected_probs /= expected_probs.sum()
        np.testing.assert_allclose(logits, expected_logits, atol=1e-6)
        np.testing.assert_allclose(probs, expected_probs, atol=1e-7)

    first_output = out[:, 0, :width].copy()
    first_gate = gates[0].copy()
    earlier_recurrent = recurrent_out[:-1].copy()
    initial_final = final.copy()
    v[:, past + rows - 1, :width] = bf16(np.full((kv_heads, width), 3, dtype="f4"))
    alpha[-1] += 4
    recurrent_v[-1] *= -3
    assert run(*attn, *dt, *state, *readout) == 0
    assert np.max(np.abs(out[:, 0, :width] - first_output)) > .1
    np.testing.assert_array_equal(gates[0], first_gate)
    np.testing.assert_array_equal(recurrent_out[:-1], earlier_recurrent)
    assert np.max(np.abs(final - initial_final)) > .01

    # The last call must honor the capacity supplied by its entry.
    readout[6] = len(slots) - 1
    assert run(*attn, *dt, *state, *readout) != 0
