"""Exact layout and pinned projector checks for the generated base-image bridge."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_sam_connected_attention import bits, fp32
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.unlimited_ocr_bridge_v8 import unlimited_ocr_bridge_circuit


def build(folder, shape, weights):
    graph = unlimited_ocr_bridge_circuit(*shape)
    d = shape[-1]
    return compile_checked_weight_graph(
        folder,graph,weights,{k: (list(v.shape),"BF16") for k,v in weights.items()},
        source_config={"num_layers": 1, "embed_dim": d, "head_dim": d, "intermediate_size": d,
                       "num_heads": 1, "num_kv_heads": 1, "context_length": shape[0]*shape[1]+1,
                       "max_seq_len": shape[0]*shape[1]+1,
                       "activation_buffer_dtypes": dict.fromkeys(graph["activation_buffers"],"bf16")},
    )


def test_generated_bridge_rejects_old_features_and_frames_rows(tmp_path):
    weights = {
        "projector.weight": bits([[1,0,0,0],[0,0,0,1]]), "projector.bias": bits([0.5,-0.5]),
        "image_newline": bits([40,41]), "view_separator": bits([42,43]),
    }
    fn,arena,view,_ = build(tmp_path,(2,3,2,2,2),weights)
    clip, sam = view("clip_with_class",np.uint16), view("sam",np.uint16)
    clip[:] = bits([[99,99], *[[i,30+i] for i in range(6)]])
    sam[:] = bits([[50+i,10+i] for i in range(6)])
    joined = bits([[i,30+i,50+i,10+i] for i in range(6)])
    expected = bits([[0.5,9.5],[1.5,10.5],[2.5,11.5],[40,41],
                     [3.5,12.5],[4.5,13.5],[5.5,14.5],[40,41],[42,43]])
    assert fn(arena,len(arena)) == 0
    np.testing.assert_array_equal(view("joined",np.uint16),joined)
    np.testing.assert_array_equal(view("prefix",np.uint16),expected)
    # Swap equal-width patch features, preserving the CLIP class row.
    original = clip[1:].copy()
    clip[1:] = sam
    sam[:] = original
    assert fn(arena,len(arena)) == 0
    assert not np.array_equal(view("prefix",np.uint16),expected)
    sam[:] = clip[1:]
    clip[1:] = original
    assert fn(arena,len(arena)) == 0
    np.testing.assert_array_equal(view("prefix",np.uint16),expected)
    sam[-1,-1] = 0x7f80
    assert fn(arena,len(arena)) != 0
    np.testing.assert_array_equal(view("prefix",np.uint16),expected)


def test_pinned_base_bridge(tmp_path):
    directory = os.getenv("CK_UNLIMITED_OCR_BRIDGE_ASSETS")
    if not directory:
        pytest.skip("optional released bridge weights not configured")
    import torch

    def read(name,digest):
        raw = (Path(directory)/(name+".bf16")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"unexpected pinned bridge asset: {name}")
        return np.frombuffer(raw,dtype="<u2").astype(np.uint16)

    p = read("projector","6d1851ca8e30338e32d01894097808a4b99104603d684b2c5b392b20fb1918b6")
    new = read("newline","aa42e5919d53454d4e9209b912b3f7120e478f06e19a4510199f9b757743af4c")
    sep = read("separator","1ed0e1e81f4690f3e91ebe9716591466eea8adc62ac3af0e950cf415cd717384")
    weights = {"projector.bias": p[:1280], "projector.weight": p[1280:].reshape(1280,2048),
               "image_newline": new, "view_separator": sep}
    g = torch.Generator().manual_seed(1339)
    clip = torch.randint(-7,8,(257,1024),generator=g).bfloat16()/16
    sam = torch.randint(-13,14,(256,1024),generator=g).bfloat16()/32
    weight,bias = [torch.from_numpy(weights["projector."+key]).view(torch.bfloat16) for key in ("weight","bias")]
    projected = torch.nn.functional.linear(torch.cat((clip[1:],sam),dim=-1),weight,bias).reshape(16,16,1280)
    newline = torch.from_numpy(new).view(torch.bfloat16).expand(16,1,1280)
    tail = torch.from_numpy(sep).view(torch.bfloat16).reshape(1,1280)
    expected = torch.cat((torch.cat((projected,newline),dim=1).reshape(-1,1280),tail),dim=0)
    fn,arena,view,_ = build(tmp_path,(16,16,1024,1024,1280),weights)
    view("clip_with_class",np.uint16)[:] = clip.view(torch.uint16).numpy()
    view("sam",np.uint16)[:] = sam.view(torch.uint16).numpy()
    assert fn(arena,len(arena)) == 0
    result = view("prefix",np.uint16)
    np.testing.assert_array_equal(result[16:272:17],np.broadcast_to(new,(16,1280)))
    np.testing.assert_array_equal(result[-1],sep)
    delta = fp32(result).astype(np.float64)-expected.float().numpy()
    max_abs, rmse = np.abs(delta).max(), np.sqrt(np.mean(delta**2))
    print(f"Released Unlimited-OCR bridge: max_abs={max_abs:.9g} rmse={rmse:.9g}")
    assert max_abs <= 0.03125 and rmse <= 0.00390625
