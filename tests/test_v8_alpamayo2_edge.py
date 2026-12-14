"""Offline Alpamayo 2 Edge action projection replay with independent expert states."""

import ctypes
import os
import runpy
import struct

import numpy as np
import pytest

from version.v8.scripts.build_alpamayo2_edge_v8 import TRUNK, build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


@pytest.mark.parametrize("published", [False, True])
def test_action_projections(tmp_path, published):
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    graph, config, schema = build_circuit()
    generator = torch.Generator().manual_seed(711)

    def sample(*shape):
        return torch.randn(*shape, generator=generator).bfloat16()

    if published:
        path = os.getenv("CK_ALPAMAYO2_WEIGHTS")
        if not path:
            pytest.skip("set CK_ALPAMAYO2_WEIGHTS to the captured projections")
        with np.load(path) as archive:
            native = dict(archive)
        weights = {k: (torch.from_numpy(v).bfloat16() if schema[k][1] == "F32"
                       else torch.from_numpy(v).view(torch.bfloat16)) for k, v in native.items()}
    else:
        weights = {k: (sample(*shape) / 32 if len(shape) == 2 or k.endswith("bias")
                       else 1 + sample(*shape) / 16) for k, (shape, _) in schema.items()}

    def bits(x):
        return x.contiguous().view(torch.uint16).numpy()

    if not published:
        native = {k: v.float().numpy() if schema[k][1] == "F32" else bits(v) for k, v in weights.items()}
    encode, arena, view, lib = compile_checked_weight_graph(
        tmp_path, graph, native, schema, source_config=config)
    readout = lib.ck_alpamayo_readout
    readout.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    readout.restype = ctypes.c_int

    def linear(x, key):
        return F.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    def check(name, expected):
        got = torch.from_numpy(view(name, np.uint16)).view(torch.bfloat16).float()
        error = (got - expected.float()).norm() / expected.float().norm()
        print(name, "relative L2", float(error), "max abs", float((got - expected.float()).abs().max()))
        assert error < 0.01

    oracle = os.getenv("CK_ALPAMAYO2_ORACLE") if published else None
    if oracle:
        cls = runpy.run_path(oracle)["PerWaypointActionInProjV2"]
        module = cls([64, 2], 512, num_enc_layers=2, hidden_size=512).bfloat16()
        with torch.no_grad():
            for name, param in module.named_parameters():
                param.copy_(weights["expert.action_in_proj." + name])
            captured = []
            module.encoder.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
            expected = module(sample(1, 64, 2).float(), torch.tensor([[[0.375]]]))
            features, = captured
    else:
        features = sample(64, 60)
    view("features", np.uint16)[:] = bits(features)
    assert encode(arena, len(arena)) == 0
    x = features
    for idx in (0, 3):
        x = F.silu(linear(x, TRUNK + str(idx)))
        x = (x.float() * torch.rsqrt(x.float().square().mean(-1, True) + 1e-5)).bfloat16()
        x = x * weights[TRUNK + str(idx + 2) + ".weight"]
    x = linear(x, TRUNK + "6")
    norm = "expert.action_in_proj.norm."
    check("embedding", F.layer_norm(x, (512,), weights[norm + "weight"], weights[norm + "bias"]))

    if oracle:
        check("embedding", expected[0])

    hidden = sample(64, 512)
    view("hidden", np.uint16)[:] = bits(hidden)
    assert readout(arena, len(arena)) == 0
    check("velocity", linear(hidden, "expert.action_out_proj"))
    for entry, source, output in [(encode, "features", "embedding"), (readout, "hidden", "velocity")]:
        before = view(output, np.uint16).copy()
        view(source, np.uint16)[-1, -1] = 0x7FC0
        assert entry(arena, len(arena)) != 0
        np.testing.assert_array_equal(view(output, np.uint16), before)


@pytest.mark.parametrize("header", [b"", b"{}", b'{"expert.action_in_proj.encoder.trunk.0.bias":{"dtype":"F32"}}'])
def test_invalid_checkpoint_rejected(tmp_path, monkeypatch, header):
    from tests import capture_alpamayo2_edge_v8 as capture

    shard = struct.pack("<Q", len(header)) + header
    monkeypatch.setattr(capture, "fetch_span", lambda url, start, stop: shard[start:stop])
    output = tmp_path / "invalid.npz"
    with pytest.raises(ValueError, match="header length|checkpoint layout"):
        capture.capture(output)
    assert not output.exists()
