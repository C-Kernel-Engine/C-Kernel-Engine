"""Check register isolation and the adaptive BF16 output through generated C."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_reki_adaptive_norm_v8 import build_circuit, build_mlp_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def bits(tensor, torch):
    return tensor.contiguous().view(torch.uint16).numpy()


def check_generated(tmp_path, torch, hidden, modulation, weight, register_rows, oracle):
    rows, width = hidden.shape
    graph, config, schema = build_circuit(rows, width, register_rows)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, {"register_weight": bits(weight, torch)}, schema, source_config=config,
    )
    source = view("input", np.uint16)
    conditioned = view("modulation", np.uint16)
    source[:] = bits(hidden, torch)
    conditioned[:] = bits(modulation, torch)
    assert run(arena, len(arena)) == 0
    with torch.inference_mode():
        expected, gate = oracle(hidden, modulation)
    output = view("output", np.uint16)
    gates = view("gate", np.uint16)
    observed = (output.astype(np.uint32) << 16).view(np.float32)
    np.testing.assert_allclose(observed, expected.float().numpy(), rtol=0.008, atol=1e-6)
    np.testing.assert_array_equal(gates, bits(gate.expand_as(hidden), torch))

    baseline, initial_gate = output.copy(), gates.copy()
    conditioned[:] = bits(modulation + 0.5, torch)
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output[:register_rows], baseline[:register_rows])
    np.testing.assert_array_equal(gates[:register_rows], initial_gate[:register_rows])
    assert np.any(output[register_rows:] != baseline[register_rows:])

    changed, changed_gate = output.copy(), gates.copy()
    source[-1, -1] = 0x7FC0
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(output, changed)
    np.testing.assert_array_equal(gates, changed_gate)

    source[:] = bits(hidden, torch)
    conditioned[:] = bits(modulation, torch)
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output, baseline)
    np.testing.assert_array_equal(gates, initial_gate)


def test_adaptive_bf16_norm(tmp_path):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(882)
    hidden = torch.randn((5, 13), generator=rng).bfloat16()
    modulation = (torch.randn((3, 13), generator=rng) * 0.25).bfloat16()
    weight = (torch.randn(13, generator=rng) * 0.25).bfloat16()
    register_rows = 2

    def oracle(source, condition):
        x = source.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        scale, shift, gate = condition.float().unbind()
        output = torch.cat((x[:register_rows] * (1 + weight.float()),
                            x[register_rows:] * (1 + scale) + shift))
        gates = torch.cat((torch.ones_like(x[:register_rows]), gate.expand_as(x[register_rows:])))
        return output.bfloat16(), gates.bfloat16()

    check_generated(tmp_path, torch, hidden, modulation, weight, register_rows, oracle)


@pytest.fixture(scope="module")
def released_checkpoint():
    checkpoint, reference = os.environ.get("CK_REKI_LIBERO_CHECKPOINT"), os.environ.get("CK_REKI_REFERENCE")
    if not checkpoint or not reference:
        pytest.skip("CK_REKI_LIBERO_CHECKPOINT and CK_REKI_REFERENCE are required")
    reference = Path(reference).resolve()
    assert subprocess.check_output(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True,
    ).strip() == "62c9aa5b66ce2353d017148cb53a98cd63298296"
    with Path(checkpoint).open("rb") as artifact:
        assert hashlib.file_digest(artifact, "sha256").hexdigest() == (
            "255eae607b3e6d79ac16b03f73a5cb0c642547e08a32011afb417c5349915179"
        )
    return str(checkpoint), reference


def test_libero_checkpoint_adaptive_norm(tmp_path, monkeypatch, released_checkpoint):
    checkpoint, reference = released_checkpoint
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    monkeypatch.syspath_prepend(str(reference))
    from reki.vlm.adarms import RegisterAdaRMSNorm, modulated_norm

    assert Path(sys.modules[modulated_norm.__module__].__file__).resolve().is_relative_to(reference)
    prefix = "model.vlm_with_expert.action_expert.layers.0.input_layernorm."
    with safe_open(checkpoint, framework="pt", device="cpu") as model:
        weight = model.get_tensor(prefix + "register_weight")
        dense = model.get_tensor(prefix + "dense.weight")
        bias = model.get_tensor(prefix + "dense.bias")
    assert weight.shape == (768,) and weight.dtype == torch.bfloat16
    norm = RegisterAdaRMSNorm(768, cond_dim=768).eval()
    with torch.no_grad():
        norm.register_weight.copy_(weight)
    rng = torch.Generator().manual_seed(882)
    hidden = torch.randn((42, 768), generator=rng).bfloat16()
    conditioning = torch.randn((1, 768), generator=rng).bfloat16()
    modulation = torch.nn.functional.linear(conditioning, dense, bias).reshape(3, 768)
    register_rows = 32
    is_register = torch.arange(hidden.shape[0]) < register_rows

    def oracle(source, condition):
        return modulated_norm(norm, source, condition.flatten(), is_register=is_register)

    check_generated(tmp_path, torch, hidden, modulation, weight, register_rows, oracle)


def check_mlp(path, torch, hidden, modulation, weights, register_rows):
    rows, width = hidden.shape
    inner = weights["mlp.gate_proj.weight"].shape[0]
    graph, config, schema = build_mlp_circuit(rows, width, register_rows, inner)
    run, arena, view, _ = compile_checked_weight_graph(
        path, graph, {name: bits(tensor, torch) for name, tensor in weights.items()},
        schema, source_config=config,
    )
    view("input", np.uint16)[:] = bits(hidden, torch)
    view("modulation", np.uint16)[:] = bits(modulation, torch)
    assert run(arena, len(arena)) == 0

    x = hidden.float()
    rms = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)
    scale, shift, gate = modulation.float().unbind()
    features = torch.cat((
        rms[:register_rows] * (1 + weights["register_weight"].float()),
        rms[register_rows:] * (1 + scale) + shift,
    )).bfloat16()
    gate = torch.cat((torch.ones_like(x[:register_rows]), gate.expand_as(x[register_rows:]))).bfloat16()
    linear = torch.nn.functional.linear
    silu = torch.nn.functional.silu
    expected = {"normalized": features}
    expected["up"] = linear(features, weights["mlp.up_proj.weight"])
    expected["mlp_gate"] = linear(features, weights["mlp.gate_proj.weight"])
    expected["activated"] = silu(expected["mlp_gate"]) * expected["up"]
    expected["down"] = linear(expected["activated"], weights["mlp.down_proj.weight"])
    expected["gated_down"] = gate * expected["down"]
    expected["output"] = hidden + expected["gated_down"]
    for name, value in expected.items():
        actual = (view(name, np.uint16).astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_allclose(actual, value.float().numpy(), rtol=0.025, atol=0.008, err_msg=name)
    np.testing.assert_array_equal(view("gate", np.uint16), bits(gate, torch))
    # A second valid request changes the action rows, with register output fixed.
    out = view("output", np.uint16)
    saved = out.copy()
    view("modulation", np.uint16)[:] = bits(modulation + 0.5, torch)
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(out[:register_rows], saved[:register_rows])
    assert np.any(out[register_rows:] != saved[register_rows:])


def test_reki_generated_mlp(tmp_path):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(281)
    _, _, schema = build_mlp_circuit(6, 17, 2, 23)
    weights = {name: (torch.randn(shape, generator=rng) * 0.2).bfloat16()
               for name, (shape, _) in schema.items()}
    x = torch.randn((6, 17), generator=rng).bfloat16()
    cond = (torch.randn((3, 17), generator=rng) * 0.3).bfloat16()
    check_mlp(tmp_path, torch, x, cond, weights, 2)


def test_libero_checkpoint_generated_mlp(tmp_path, released_checkpoint):
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    checkpoint, _ = released_checkpoint
    prefix = "model.vlm_with_expert.action_expert.layers.0."
    norm = prefix + "post_attention_layernorm."
    _, _, schema = build_mlp_circuit(42, 768, 32, 3072)
    with safe_open(checkpoint, framework="pt", device="cpu") as model:
        weights = {
            name: model.get_tensor((norm if name == "register_weight" else prefix) + name)
            for name in schema
        }
        dense = model.get_tensor(norm + "dense.weight")
        bias = model.get_tensor(norm + "dense.bias")
    rng = torch.Generator().manual_seed(281)
    x = (torch.randn((42, 768), generator=rng) * 0.25).bfloat16()
    cond = torch.randn((1, 768), generator=rng).bfloat16()
    modulation = torch.nn.functional.linear(cond, dense, bias).reshape(3, 768)
    check_mlp(tmp_path, torch, x, modulation, weights, 32)
