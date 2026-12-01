"""Generated, reusable-arena SAM execution on pinned publisher weights."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from tests.test_v8_sam_connected_attention import bits, fp32, pytorch_full_block
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.sam_attention_circuit_v8 import (
    prepare_sam_base_rgb,
    sam_activation_dtypes,
    sam_image_encoder_circuit,
    sam_image_stack_circuit,
    sam_neck_circuit,
)


def _check_file(path, digest):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError(f"unexpected pinned SAM input: {path.name}")


def pinned_sam_tensors(root):
    header, weights = root / "header.json", root / "sam.bf16"
    _check_file(header, "734fc1d13a67e9db0da68614c8f8c58d8bdde098404cdda6face2c50129c21a5")
    _check_file(weights, "b38b7e32191897fd821bd563d9c41f3e0b9a0316b55075561052b2544fb8e7b6")
    entries = json.loads(header.read_bytes())
    raw = np.memmap(weights, dtype="<u2", mode="r")

    def tensor(name):
        entry = entries["model.sam_model." + name]
        start, end = [offset + 334640 - 5875050800 for offset in entry["data_offsets"]]
        if entry["dtype"] != "BF16" or not 0 <= start < end <= raw.nbytes or (start | end) & 1:
            raise ValueError(f"invalid pinned SAM tensor: {name}")
        return np.array(raw[start//2:end//2], dtype=np.uint16).reshape(entry["shape"])

    return tensor


def block_weights(tensor, index):
    root = f"blocks.{index}."
    return {
        key: tensor(root + value) for key, value in {
            "qkv.weight": "attn.qkv.weight", "qkv.bias": "attn.qkv.bias",
            "proj.weight": "attn.proj.weight", "proj.bias": "attn.proj.bias",
            "rel.h": "attn.rel_pos_h", "rel.w": "attn.rel_pos_w",
            "norm1.weight": "norm1.weight", "norm1.bias": "norm1.bias",
            "norm2.weight": "norm2.weight", "norm2.bias": "norm2.bias",
            "mlp_up.weight": "mlp.lin1.weight", "mlp_up.bias": "mlp.lin1.bias",
            "mlp_down.weight": "mlp.lin2.weight", "mlp_down.bias": "mlp.lin2.bias",
        }.items()
    }


def neck_weights(tensor):
    return {name: tensor(name) for name in ("neck.0.weight", "neck.1.weight", "neck.1.bias",
                                           "neck.2.weight", "neck.3.weight", "neck.3.bias",
                                           "net_2.weight", "net_3.weight")}


def neck_native(weights):
    return {name: value.reshape(value.shape[0],-1) if value.ndim == 4 else value
            for name, value in weights.items()}


def pytorch_neck(torch, hidden, weights):
    def conv(x, name, *, stride=1, padding=0):
        return torch.nn.functional.conv2d(x,weights[name+".weight"],stride=stride,padding=padding)

    def norm(x, name):
        center = x-x.mean(1,keepdim=True)
        variance = center.pow(2).mean(1,keepdim=True)
        return (center/(variance+1e-6).sqrt() * weights[name+".weight"][None,:,None,None]
                + weights[name+".bias"][None,:,None,None])

    x = norm(conv(hidden,"neck.0"),"neck.1")
    x = norm(conv(x,"neck.2",padding=1),"neck.3")
    return conv(conv(x,"net_2",stride=2,padding=1),"net_3",stride=2,padding=1)


def setup_graph(folder, graph, weights, width, heads, tokens):
    return compile_checked_weight_graph(
        folder, graph, weights,
        {k: (list(v.shape), "F32" if v.dtype == np.float32 else "BF16") for k,v in weights.items()},
        source_config={"num_layers": 1, "embed_dim": width, "head_dim": width//heads,
                       "intermediate_size": 4*width, "num_heads": heads, "num_kv_heads": heads,
                       "context_length": tokens, "max_seq_len": tokens,
                       "activation_buffer_dtypes": sam_activation_dtypes(graph)},
    )


def test_sam_stack_uses_two_reusable_workspaces():
    windows = tuple((64,64) if i in (2,5,8,11) else (14,14) for i in range(12))
    graph = sam_image_stack_circuit(1024,1024,16,windows,12,64,3072)
    slots = graph["activation_bindings"]
    assert slots["block_1__norm1_in"] == slots["block_10__norm1_in"] == "norm1_in"
    assert slots["block_2__query"] == slots["block_11__query"] != slots["block_3__query"]
    assert slots["block_11__block_output"] == "encoder_output"
    short = sam_image_stack_circuit(1024,1024,16,windows[:3],12,64,3072)
    assert graph["activation_buffers"] == short["activation_buffers"] | {
        "block_2__block_output": {"shape": [4096,768]},
    }


def _small_neck_weights():
    weights = {
        "neck.0.weight": bits([[1,0,0,0],[0,1,0,0]]),
        "neck.1.weight": bits([1,1]), "neck.1.bias": bits([0,0]),
        "neck.2.weight": np.zeros((2,18),np.uint16),
        "neck.3.weight": bits([1,1]), "neck.3.bias": bits([1,-1]),
        "net_2.weight": np.zeros((4,18),np.uint16),
        "net_3.weight": np.zeros((8,36),np.uint16),
    }
    weights["net_2.weight"][0,4] = bits(1)
    weights["net_2.weight"][1,13] = bits(1)
    weights["net_3.weight"][0,4] = bits(1)
    weights["net_3.weight"][1,13] = bits(1)
    weights["net_3.weight"][2,0] = bits(1)
    return weights


def test_generated_sam_neck_packs_borders_and_checks_storage(tmp_path):
    h,w,d = 3,5,4
    weights = _small_neck_weights()
    rng = np.random.default_rng(1319)
    hidden = bits(rng.integers(-8,9,(h,w,d)).astype(np.float32)/4)
    fn, arena, view, _ = setup_graph(tmp_path,sam_neck_circuit(h,w,d,2),weights,d,1,h*w)
    src = view("neck_input",np.uint16)
    src[:] = hidden.reshape(-1,d)
    assert fn(arena,len(arena)) == 0
    padded = np.pad(view("neck_norm1",np.uint16).reshape(h,w,2),((1,1),(1,1),(0,0)))
    rows = np.lib.stride_tricks.sliding_window_view(padded,(3,3),axis=(0,1)).reshape(h*w,18)
    np.testing.assert_array_equal(view("neck_spatial_rows",np.uint16),rows)
    expected = bits([[1,-1,0,0,0,0,0,0]]*2)
    np.testing.assert_array_equal(view("sam_features",np.uint16),expected)
    src[-1,-1] = 0x7f80
    assert fn(arena,len(arena)) != 0
    np.testing.assert_array_equal(view("sam_features",np.uint16),expected)


def test_generated_sam_encoder_reuses_and_connects_both_geometries(tmp_path):
    h,w,d = 3,5,4
    windows = ((2,3),(3,5),(2,3))
    rgb = (np.arange(h*w*3)*37 % 256).astype(np.uint8).reshape(h,w,3)
    weights = {
        **_small_neck_weights(),
        "patch.weight": bits(np.eye(d,3,dtype=np.float32)),
        "patch.bias": np.zeros(d,np.uint16),
        "absolute_position": np.zeros(h*w*d,np.uint16),
    }
    patches = (rgb.reshape(-1,3).astype(np.float32)/255-0.5)/0.5
    expected = bits(np.pad(patches,((0,0),(0,1))))
    for i,(wh,ww) in enumerate(windows):
        prefix = f"block_{i}__" if i else ""
        bias = bits([0.125*(i+1),-0.25*(i+1),0.5,0])
        block = {
            "qkv.weight": np.zeros((3*d,d),np.uint16), "qkv.bias": np.zeros(3*d,np.uint16),
            "proj.weight": np.zeros((d,d),np.uint16), "proj.bias": bias,
            "rel.h": np.zeros((2*wh-1,d),np.uint16), "rel.w": np.zeros((2*ww-1,d),np.uint16),
            "norm1.weight": np.ones(d,np.float32), "norm1.bias": np.zeros(d,np.float32),
            "norm2.weight": np.ones(d,np.float32), "norm2.bias": np.zeros(d,np.float32),
            "mlp_up.weight": np.zeros((1,d),np.uint16), "mlp_up.bias": np.zeros(1,np.uint16),
            "mlp_down.weight": np.zeros((d,1),np.uint16), "mlp_down.bias": np.zeros(d,np.uint16),
        }
        weights.update({prefix+k: v for k,v in block.items()})
        expected = bits(fp32(expected)+fp32(bias))
    graph = sam_image_encoder_circuit(h,w,1,windows,1,d,1,neck_channels=2)
    fn, arena, view, _ = setup_graph(tmp_path,graph,weights,d,1,h*w)
    view("rgb",np.uint8)[:] = rgb
    assert fn(arena,len(arena)) == 0
    np.testing.assert_array_equal(view("encoder_output",np.uint16),expected)
    np.testing.assert_array_equal(view("neck_pointwise",np.uint16),expected[:,:2])
    np.testing.assert_array_equal(view("sam_features",np.uint16),bits([[1,-1,0,0,0,0,0,0]]*2))


def test_pinned_sam_neck_identical_input(tmp_path):
    root = os.getenv("CK_SAM_FULL_ASSETS")
    if not root:
        pytest.skip("optional full pinned SAM weights not configured")
    import torch
    weights = neck_weights(pinned_sam_tensors(Path(root)))
    g = torch.Generator().manual_seed(1319)
    src = torch.randint(-24,25,(1,768,8,12),generator=g).bfloat16()/32
    refs = {k: torch.from_numpy(v).view(torch.bfloat16) for k,v in weights.items()}
    expected = pytorch_neck(torch,src,refs).permute(0,2,3,1).reshape(-1,1024).float().numpy()
    fn, arena, view, _ = setup_graph(tmp_path,sam_neck_circuit(8,12,768),neck_native(weights),768,12,96)
    view("neck_input",np.uint16)[:] = src.permute(0,2,3,1).reshape(-1,768).view(torch.uint16).numpy()
    assert fn(arena,len(arena)) == 0
    delta = fp32(view("sam_features",np.uint16)).astype(np.float64)-expected
    print(f"Identical-input SAM neck: max_abs={np.abs(delta).max():.9g} rmse={np.sqrt(np.mean(delta**2)):.9g}")
    np.testing.assert_allclose(fp32(view("sam_features",np.uint16)),expected,rtol=0.02,atol=0.01)


def test_pinned_receipt_full_sam_stack(tmp_path):
    root = os.getenv("CK_SAM_FULL_ASSETS")
    if not root:
        pytest.skip("optional full pinned SAM weights not configured")
    import torch
    from PIL import Image, ImageOps
    tensor = pinned_sam_tensors(Path(root))
    patch = tensor("patch_embed.proj.weight")
    bias = tensor("patch_embed.proj.bias")
    pos = tensor("pos_embed")
    blocks = [block_weights(tensor, i) for i in range(12)]
    windows = tuple(64 if i in (2,5,8,11) else 14 for i in range(12))
    weights = {"patch.weight": patch.reshape(768,768), "patch.bias": bias,
               "absolute_position": pos.reshape(-1)}
    for i, block in enumerate(blocks):
        prefix = f"block_{i}__" if i else ""
        weights.update({prefix+k: fp32(v) if k.startswith("norm") else v for k,v in block.items()})
    neck = neck_weights(tensor)
    weights.update(neck_native(neck))

    source = Path(__file__).parent / "fixtures" / "nano_vl_ocr" / "receipt.png"
    with Image.open(source) as base:
        doc = ImageOps.expand(base, border=(0,128,0,128), fill=(250,250,250))
        rgb = np.array(prepare_sam_base_rgb(doc))
        oracle_rgb = np.array(ImageOps.pad(doc,(1024,1024),color=(127,127,127)))
    np.testing.assert_array_equal(rgb,oracle_rgb)
    graph = sam_image_encoder_circuit(1024,1024,16,tuple((w,w) for w in windows),12,64,3072)
    fn, arena, view, _ = setup_graph(tmp_path,graph,weights,768,12,4096)
    view("rgb",np.uint8)[:] = rgb
    start = perf_counter()
    assert fn(arena,len(arena)) == 0
    print(f"Generated SAM encoder: {perf_counter()-start:.3f}s, arena={len(arena)} bytes", flush=True)

    def bf16(value):
        return torch.from_numpy(value).view(torch.bfloat16)

    start = perf_counter()
    with torch.inference_mode():
        chw = torch.from_numpy(oracle_rgb).permute(2,0,1).float().div(255).sub(0.5).div(0.5).bfloat16()
        hidden = torch.nn.functional.conv2d(chw[None],bf16(patch),bf16(bias),stride=16)[0].permute(1,2,0)
        hidden = hidden + bf16(pos).reshape(64,64,768)
        for window, block in zip(windows,blocks):
            hidden = pytorch_full_block(torch,hidden,{k: bf16(v) for k,v in block.items()},window=window)
        features = pytorch_neck(torch,hidden.permute(2,0,1)[None],{k: bf16(v) for k,v in neck.items()})
    print(f"PyTorch SAM encoder: {perf_counter()-start:.3f}s", flush=True)
    delta = fp32(view("encoder_output",np.uint16)).reshape(64,64,768).astype(np.float64)-hidden.float().numpy()
    max_abs, rmse = np.abs(delta).max(), np.sqrt(np.mean(delta**2))
    print(f"SAM block 11: max_abs={max_abs:.9g} rmse={rmse:.9g}", flush=True)
    assert max_abs <= 2.0 and rmse <= 0.125
    delta = fp32(view("sam_features",np.uint16)).astype(np.float64)-features.permute(0,2,3,1).reshape(-1,1024).float().numpy()
    max_abs, rmse = np.abs(delta).max(), np.sqrt(np.mean(delta**2))
    print(f"SAM features: max_abs={max_abs:.9g} rmse={rmse:.9g}", flush=True)
    assert max_abs <= 1.0 and rmse <= 0.0625
