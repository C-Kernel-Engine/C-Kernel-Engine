"""Test generated primary visual tokens and all three route-specific DeepStack streams."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_unlimited_ocr_clip import bits, fp32
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.granite_docling_connector_v8 import granite_docling_connector_circuit


BASE = "model.vision_model.connector."


def build(folder, route, geometry, weights):
    graph,dtypes = granite_docling_connector_circuit(route,*geometry)
    rows,width = graph["activation_buffers"]["prefix"]["shape"]
    return compile_checked_weight_graph(
        folder,graph,weights,{k:(list(v.shape),"F32" if v.dtype == np.float32 else "BF16") for k,v in weights.items()},
        source_config={"num_layers": 1,"embed_dim": width,"head_dim": width,"intermediate_size": width,
                       "num_heads": 1,"num_kv_heads": 1,"context_length": rows,"max_seq_len": rows,
                       "activation_buffer_dtypes": dtypes},
    )


@pytest.mark.parametrize("route,factor",[("coarse",4),("fine",2)])
def test_generated_connector_publishes_four_distinct_outputs(tmp_path,route,factor):
    packed = 2 * factor**2
    rows = (4//factor) * (8//factor)
    weights = {}

    def norm(name,size,bias=0):
        weights[BASE+name+".weight"] = np.zeros(size,np.float32)
        weights[BASE+name+".bias"] = np.full(size,bias,np.float32)

    norm("ln_in",2)
    norm("ln_mid",4)
    norm("ln_out",4,1)
    weights[BASE+"mlp_fc2.weight"] = bits(np.eye(4))
    weights[BASE+route+".projection.weight"] = bits(np.zeros((4,packed)))
    weights[BASE+route+".fixed_position"] = bits(np.zeros((rows,4)))
    for i in range(3):
        stem = f"{route}.deepstack_mergers.{i}."
        norm(stem+"layer_norm",packed)
        weights[BASE+stem+"linear_1.weight"] = bits(np.zeros((4,packed)))
        weights[BASE+stem+"linear_1.bias"] = bits(np.full(4,i+1))
        weights[BASE+stem+"linear_2.weight"] = bits(np.eye(4))
        weights[BASE+stem+"linear_2.bias"] = bits(np.zeros(4))
    fn,arena,view,_ = build(tmp_path,route,(4,8,2,4),weights)
    for name in ("encoder_final","tap_0","tap_1","tap_2"):
        view(name,np.uint16)[:] = bits(np.arange(64).reshape(32,2))
    assert fn(arena,len(arena)) == 0
    np.testing.assert_array_equal(view("prefix",np.uint16),bits(np.ones((rows,4))))
    for i in range(3):
        x = i+1
        value = x * (1+math.erf(x/math.sqrt(2)))/2
        np.testing.assert_array_equal(view(f"deepstack_{i}",np.uint16),bits(np.full((rows,4),value)))


def checkpoint_weights(root,route):
    header = (root/"header.json").read_bytes()
    assert hashlib.sha256(header).hexdigest() == "c48e64ec689753df61a785f998a9d03c2db68c91ba8959a81d42c0560038eeb5"
    data = (root/"vision-connectors-all.bf16").read_bytes()
    assert hashlib.sha256(data).hexdigest() == "a290618911134f019aaf363492bb8d6655630e5e9db5b117f8c73e7883c5ea1b"
    result = {}
    for name,entry in json.loads(header).items():
        if not name.startswith(BASE) or name[len(BASE):].startswith(("fine." if route == "coarse" else "coarse.")):
            continue
        begin,end = (off-773463044 for off in entry["data_offsets"])
        assert entry["dtype"] == "BF16" and 0 <= begin < end <= len(data)
        result[name] = np.frombuffer(memoryview(data)[begin:end],dtype="<u2").astype(np.uint16).reshape(entry["shape"])
    assert len(result) == 26
    return result


def _with_native_position(weights, route):
    weights = dict(weights)
    n = 8 if route == "coarse" else 16
    axis = np.arange(n, dtype=np.float64)
    frequencies = 1 / 10000 ** (np.arange(256, dtype=np.float64) / 256)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    x, y = xx.reshape(-1, 1) * frequencies, yy.reshape(-1, 1) * frequencies
    weights[BASE + route + ".fixed_position"] = bits(np.concatenate((np.sin(x), np.cos(x), np.sin(y), np.cos(y)), axis=-1))
    for name, value in list(weights.items()):
        if any(part in name for part in (".ln_in.", ".ln_mid.", ".ln_out.", ".layer_norm.")):
            weights[name] = fp32(value)
    return weights


def connector_native_weights(root, route):
    return _with_native_position(checkpoint_weights(Path(root), route), route)


def connector_reference(torch, root, route):
    import torch.nn.functional as F

    factor = 4 if route == "coarse" else 2
    weights = checkpoint_weights(Path(root), route)
    params = {name: torch.from_numpy(v).view(torch.bfloat16) for name,v in weights.items()}
    n, packed = 32 // factor, 768*factor**2

    def pack(x):
        return (x.view(32, n, 768*factor).permute(1,0,2)
                .reshape(n,n,packed).permute(1,0,2).reshape(n*n,packed))

    def norm(x, name):
        return F.layer_norm(x,(x.shape[-1],),params[BASE+name+".weight"],params[BASE+name+".bias"],1e-5)

    def proj(x, name):
        return F.linear(x,params[BASE+name+".weight"],params.get(BASE+name+".bias"))

    # The checkpoint's nonpersistent position buffer is baked once, not a runtime model operation.
    native_weights = _with_native_position(weights, route)
    fixed_name = BASE+route+".fixed_position"
    axis = torch.arange(n,dtype=torch.float64)
    yy,xx = torch.meshgrid(axis,axis,indexing="ij")
    omega = 1 / 10000 ** (torch.arange(256,dtype=torch.float64)/256)
    sx,sy = xx.flatten().outer(omega),yy.flatten().outer(omega)
    oracle_pos = torch.cat((sx.sin(),sx.cos(),sy.sin(),sy.cos()),dim=1).float().bfloat16()
    np.testing.assert_array_equal(native_weights[fixed_name],oracle_pos.view(torch.uint16).numpy())

    def evaluate(inputs):
        expected = {}
        projected = proj(pack(norm(inputs[0],"ln_in")),route+".projection") + oracle_pos
        expected["prefix"] = norm(proj(F.gelu(norm(projected,"ln_mid")),"mlp_fc2"),"ln_out")
        for i,src in enumerate(inputs[1:]):
            stem = f"{route}.deepstack_mergers.{i}."
            expected[f"deepstack_{i}"] = proj(F.gelu(proj(norm(pack(src.contiguous()),stem+"layer_norm"),stem+"linear_1")),
                                              stem+"linear_2")
        return expected

    return native_weights,evaluate


@pytest.mark.parametrize("route",["coarse","fine"])
def test_released_connector_and_deepstack_mergers(tmp_path,route):
    root = os.environ.get("CK_GRANITE_DOCLING_FULL_CONNECTOR_ASSETS")
    if not root:
        pytest.skip("optional full Granite Docling connector weights not configured")
    torch = pytest.importorskip("torch")
    weights,evaluate = connector_reference(torch,root,route)
    g = torch.Generator().manual_seed(1397)
    inputs = [(torch.randn(1024,768,generator=g)*0.25).bfloat16() for _ in range(4)]
    with torch.inference_mode():
        expected = evaluate(inputs)
    fn,arena,view,_ = build(tmp_path,route,(32,32,768,1024),weights)
    for name,src in zip(("encoder_final","tap_0","tap_1","tap_2"),inputs):
        view(name,np.uint16)[:] = src.view(torch.uint16).numpy()
    assert fn(arena,len(arena)) == 0
    errors = []
    for name,result in expected.items():
        delta = fp32(view(name,np.uint16)).astype(np.float64)-result.float().numpy()
        peak,rms = np.abs(delta).max(),np.sqrt(np.mean(delta**2))
        print(f"{route} {name}: max={peak:.9g}, rmse={rms:.9g}")
        errors.append((name,peak,rms))
    assert all(peak <= 0.25 and rms <= 0.015 for _,peak,rms in errors), errors
