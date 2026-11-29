"""Compare generated indexed BF16 action ingress and readout with PyTorch."""

import ctypes
import hashlib
import os
from pathlib import Path
import runpy
import subprocess

import numpy as np
import pytest

from version.v8.scripts.build_indexed_action_projection_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def bits(torch, value):
    return value.contiguous().view(torch.uint16).numpy()


def as_float(value):
    return (value.astype(np.uint32) << 16).view(np.float32)


def run_case(folder, torch, actions, hidden, weights, domains, oracle):
    rows, action_width = actions.shape
    hidden_width = hidden.shape[1]
    banks = len(weights["ingress.bias"])
    graph, config, schema = build_circuit(rows, action_width, hidden_width, banks)
    encode, arena, view, library = compile_checked_weight_graph(
        folder, graph, {name: bits(torch, w) for name, w in weights.items()}, schema, source_config=config,
    )
    readout = library.ck_action_readout
    readout.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    readout.restype = ctypes.c_int

    view("actions", np.uint16)[:] = bits(torch, actions)
    view("hidden", np.uint16)[:] = bits(torch, hidden)
    ids = view("domains", np.int32)
    out = view("action_embedding", np.uint16)
    velocity = view("velocity", np.uint16)

    def check(order):
        ids[:] = order.numpy()
        assert encode(arena, len(arena)) == 0
        assert readout(arena, len(arena)) == 0
        expected = {
            "projected": oracle("ingress", actions, order),
            "velocity": oracle("readout", hidden, order),
        }
        expected["action_embedding"] = expected["projected"] + weights["modality_bias"]
        metrics = {}
        for name, value in expected.items():
            actual = view(name, np.uint16)
            delta = as_float(actual) - value.float().numpy()
            metrics[name] = (int(np.count_nonzero(delta)), float(np.abs(delta).max()))
            np.testing.assert_allclose(as_float(actual), value.float().numpy(), rtol=0.008, atol=1e-6)
        return metrics

    metrics = check(domains)
    original, original_velocity = out.copy(), velocity.copy()
    rotated = domains.roll(1)
    check(rotated)
    assert np.any(out != original)
    assert np.any(velocity != original_velocity)
    baseline, baseline_velocity = out.copy(), velocity.copy()
    for invalid in (-1, banks):
        ids[-1] = invalid
        assert encode(arena, len(arena)) != 0
        assert readout(arena, len(arena)) != 0
        np.testing.assert_array_equal(out, baseline)
        np.testing.assert_array_equal(velocity, baseline_velocity)

    ids[:] = domains.numpy()
    view("actions", np.uint16)[-1, -1] = 0x7FC0
    assert encode(arena, len(arena)) != 0
    np.testing.assert_array_equal(out, baseline)
    view("actions", np.uint16)[:] = bits(torch, actions)
    check(domains)
    np.testing.assert_array_equal(out, original)
    np.testing.assert_array_equal(velocity, original_velocity)
    return metrics


def test_generated_multidomain_action_interfaces(tmp_path):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(551)
    _, _, schema = build_circuit(6, 7, 11, 3)

    def value(shape):
        return (torch.randint(-6, 7, shape, generator=rng).float() / 16).bfloat16()

    weights = {name: value(shape) for name, (shape, _) in schema.items()}

    def oracle(prefix, source, ids):
        return torch.bmm(source.unsqueeze(1), weights[prefix + ".weight"][ids]).squeeze(1) + weights[prefix + ".bias"][ids]

    metrics = run_case(tmp_path, torch, value((6, 7)), value((6, 11)), weights,
                       torch.tensor([2, 1, 2, 0, 1, 0]), oracle)
    assert all(different == 0 for different, _ in metrics.values()), metrics


def test_released_cosmos_action_interfaces(tmp_path):
    archive = os.environ.get("CK_COSMOS_ACTION_WEIGHTS")
    reference = os.environ.get("CK_COSMOS_REFERENCE")
    if not archive or not reference:
        pytest.skip("released Cosmos tensor archive and pinned publisher checkout are required")
    torch = pytest.importorskip("torch")
    source = Path(reference).resolve()
    assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == (
        "a3fb34690e157972a9d04244c11b16022c9d6479"
    )
    projector = runpy.run_path(str(source / "cosmos_framework/model/generator/mot/domain_aware_linear.py"))
    expected = {
        "action_modality_embed": "19234eb16b3d140fb226243bed50c31647a3e2632aff65455b15ae37db464107",
        "action_proj_in.bias.weight": "5160c39021ab7aae2a4c33eef65ea61c2ce1b7efe7a47f6982ef7bb273e7dd26",
        "action_proj_in.fc.weight": "fedde361ffea001ede166a8a20963096234b678fb9b97ffdbc04650b1d28a651",
        "action_proj_out.bias.weight": "645fa59c283bbc3d3e22b54db840182231b95eb7dd334e562bd73ca826ba2592",
        "action_proj_out.fc.weight": "5b881de37c96c882db3955170701ea2440c31827580527e4742f2ffe24765aa8",
    }
    with np.load(archive, allow_pickle=False) as data:
        assert set(data.files) == expected.keys()
        values = {}
        for name, digest in expected.items():
            raw = data[name]
            assert raw.dtype == np.uint16
            assert hashlib.sha256(raw.tobytes()).hexdigest() == digest
            values[name] = torch.from_numpy(raw.copy()).view(torch.bfloat16)

    weights = {"modality_bias": values["action_modality_embed"]}
    models = {}
    for prefix, role, incoming, outgoing in (("ingress", "in", 64, 2048), ("readout", "out", 2048, 64)):
        w = values[f"action_proj_{role}.fc.weight"]
        b = values[f"action_proj_{role}.bias.weight"]
        model = projector["DomainAwareLinear"](incoming, outgoing, 32).bfloat16().eval()
        with torch.no_grad():
            model.fc.weight.copy_(w)
            model.bias.weight.copy_(b)
        models[prefix] = model
        weights[prefix + ".weight"] = w.reshape(32, incoming, outgoing)
        weights[prefix + ".bias"] = b
    rng = torch.Generator().manual_seed(22)
    actions = (torch.randn((5, 64), generator=rng) * 0.2).bfloat16()
    hidden = (torch.randn((5, 2048), generator=rng) * 0.2).bfloat16()
    with torch.inference_mode():
        metrics = run_case(tmp_path, torch, actions, hidden, weights, torch.tensor([3, 9, 3, 0, 31]),
                           lambda prefix, x, ids: models[prefix](x, ids))
    print(metrics, flush=True)
