"""Generated SAM-grid to CLIP rows, with the pinned publisher BF16 weights."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.unlimited_ocr_clip_v8 import clip_activation_dtypes, unlimited_ocr_clip_circuit


def bits(value):
    word = np.asarray(value, dtype=np.float32).view(np.uint32)
    return ((word + 0x7fff + ((word >> 16) & 1)) >> 16).astype(np.uint16)


def fp32(value):
    return (np.asarray(value, dtype=np.uint32) << 16).view(np.float32)


def clip_weights(tensor, layers):
    weights = {"class_embedding": tensor("embeddings.class_embedding"),
               "position_embedding": tensor("embeddings.position_embedding.weight").reshape(-1)}
    for ext in ("weight", "bias"):
        weights["pre_layrnorm."+ext] = fp32(tensor("pre_layrnorm."+ext))
    for layer in range(layers):
        dst, src = f"layers.{layer}.", f"transformer.layers.{layer}."
        for ext in ("weight", "bias"):
            for norm in ("layer_norm1", "layer_norm2"):
                weights[dst+norm+"."+ext] = fp32(tensor(src+norm+"."+ext))
            packed = tensor(src+"self_attn.qkv_proj."+ext)
            for port, array in zip(("query", "key", "value"), np.split(packed, 3, axis=0)):
                weights[dst+"self_attn."+port+"."+ext] = array
            for proj in ("self_attn.out_proj", "mlp.fc1", "mlp.fc2"):
                weights[dst+proj+"."+ext] = tensor(src+proj+"."+ext)
    return weights


def compile_clip(folder, graph, weights, width, heads, inner, rows):
    return compile_checked_weight_graph(
        folder, graph, weights,
        {name: (list(value.shape), "F32" if value.dtype == np.float32 else "BF16")
         for name, value in weights.items()},
        source_config={"num_layers": 1, "embed_dim": width, "num_heads": heads, "num_kv_heads": heads,
                       "head_dim": width//heads, "intermediate_size": inner,
                       "context_length": rows, "max_seq_len": rows,
                       "activation_buffer_dtypes": clip_activation_dtypes(graph)},
    )


def test_generated_clip_preserves_class_order_and_reuses_layer_storage(tmp_path):
    rows, width, heads, inner, layers = 5, 6, 2, 9, 3
    sh = {"embeddings.class_embedding": (width,), "embeddings.position_embedding.weight": (rows,width)}
    for stem, size in (("pre_layrnorm", width), ("layer_norm1", width), ("layer_norm2", width)):
        sh[stem+".weight"] = sh[stem+".bias"] = (size,)
    for name, out, inc in (("self_attn.qkv_proj", 3*width, width), ("self_attn.out_proj", width, width),
                           ("mlp.fc1", inner, width), ("mlp.fc2", width, inner)):
        sh[name+".weight"], sh[name+".bias"] = (out, inc), (out,)

    def tensor(name):
        leaf = name.split(".", 3)[-1] if name.startswith("transformer.layers.") else name
        shape = sh[leaf]
        if leaf == "embeddings.class_embedding":
            return bits(np.arange(width))
        if leaf == "embeddings.position_embedding.weight":
            return bits(np.arange(rows*width).reshape(shape)/16)
        if leaf == "self_attn.qkv_proj.bias":
            layer = int(name.split(".")[2])
            return bits([0]*(2*width)+[(layer+1)/16+j/32 for j in range(width)])
        if leaf in ("self_attn.out_proj.weight", "mlp.fc2.weight"):
            return bits(np.eye(*shape,dtype=np.float32))
        if leaf == "mlp.fc1.bias":
            return bits(np.linspace(-1,1,inner,dtype=np.float32))
        return bits(np.full(shape, int("norm" in leaf and leaf.endswith(".weight")), dtype=np.float32))

    graph = unlimited_ocr_clip_circuit(2,width,heads,inner,layers)
    assert graph["activation_bindings"]["layer_0__up"] == graph["activation_bindings"]["layer_2__up"]
    fn, arena, view, _ = compile_clip(tmp_path, graph, clip_weights(tensor,layers), width,heads,inner,rows)
    src = view("sam_features", np.uint16)
    src[:] = bits(np.arange((rows-1)*width).reshape(rows-1,width)/8)
    expected = np.concatenate((tensor("embeddings.class_embedding")[None,:], src), axis=0)
    assert fn(arena,len(arena)) == 0
    np.testing.assert_array_equal(view("class_and_sam",np.uint16), expected)
    np.testing.assert_array_equal(view("positioned",np.uint16),
                                  bits(fp32(expected)+fp32(tensor("embeddings.position_embedding.weight"))))
    expected_output = view("pre_norm",np.uint16).copy()
    up = fp32(tensor("transformer.layers.0.mlp.fc1.bias"))
    scaled = fp32(bits(np.float32(1.702)*up))
    activated = fp32(bits(up*fp32(bits(1/(1+np.exp(-scaled))))))
    for layer in range(layers):
        val = fp32(tensor(f"transformer.layers.{layer}.self_attn.qkv_proj.bias")[-width:])
        expected_output = bits(fp32(bits(fp32(expected_output)+val))+activated[:width])
    np.testing.assert_array_equal(view("clip_with_class",np.uint16), expected_output)
    src[-1,-1] = 0x7f80
    assert fn(arena,len(arena)) != 0
    np.testing.assert_array_equal(view("clip_with_class",np.uint16), expected_output)


def pinned_clip_tensor(weights_file, header):
    with header.open("rb") as source:
        assert hashlib.file_digest(source,"sha256").hexdigest() == "734fc1d13a67e9db0da68614c8f8c58d8bdde098404cdda6face2c50129c21a5"
    expected = {
        26929152: "ccf872b1ad7ac90aa7f853fce4049de59cca2bdddc9fe932b052ca44efb90bb8",
        606355456: "fd1eb0830ede11a7a323828bd51dca16c6a08569969baefac417bfe2b4913636",
    }
    with weights_file.open("rb") as source:
        assert hashlib.file_digest(source,"sha256").hexdigest() == expected[weights_file.stat().st_size]
    entries = json.loads(header.read_bytes())
    raw = np.memmap(weights_file,dtype="<u2",mode="r")

    def tensor(name):
        entry = entries["model.vision_model."+name]
        start, end = [offset-6065857024 for offset in entry["data_offsets"]]
        if entry["dtype"] != "BF16" or not 0 <= start < end <= raw.nbytes or (start | end) & 1:
            raise ValueError(f"invalid pinned CLIP tensor: {name}")
        return np.array(raw[start//2:end//2],dtype=np.uint16).reshape(entry["shape"])

    return tensor


def torch_clip(torch, tensor, sam, layers):
    def weight(name):
        return torch.from_numpy(tensor(name)).view(torch.bfloat16)

    def norm(src, stem):
        return torch.nn.functional.layer_norm(src,(1024,),weight(stem+".weight"),weight(stem+".bias"),1e-5)

    def linear(src, stem):
        return torch.nn.functional.linear(src,weight(stem+".weight"),weight(stem+".bias"))

    positioned = torch.cat((weight("embeddings.class_embedding")[None,:],sam),dim=0)
    positioned = positioned + weight("embeddings.position_embedding.weight")
    x = norm(positioned,"pre_layrnorm")
    for layer in range(layers):
        root = f"transformer.layers.{layer}."
        qkv = linear(norm(x,root+"layer_norm1"),root+"self_attn.qkv_proj")
        q,k,v = qkv.reshape(x.shape[0],3,16,64).permute(1,2,0,3)
        context = torch.nn.functional.scaled_dot_product_attention(q[None],k[None],v[None])[0]
        x = x + linear(context.transpose(0,1).reshape(x.shape),root+"self_attn.out_proj")
        up = linear(norm(x,root+"layer_norm2"),root+"mlp.fc1")
        x = x + linear(up*torch.sigmoid(1.702*up),root+"mlp.fc2")
    return positioned,x


def test_pinned_clip_on_identical_sam_grid(tmp_path):
    asset = os.getenv("CK_UNLIMITED_OCR_CLIP_ASSET")
    if not asset:
        pytest.skip("optional pinned CLIP weights not configured")
    torch = pytest.importorskip("torch")
    file = Path(asset)
    layers = 24 if file.stat().st_size == 606355456 else 1
    tensor = pinned_clip_tensor(file,Path(os.environ["CK_UNLIMITED_OCR_CLIP_HEADER"]))
    graph = unlimited_ocr_clip_circuit(layers=layers)
    fn,arena,view,_ = compile_clip(tmp_path,graph,clip_weights(tensor,layers),1024,16,4096,257)
    g = torch.Generator().manual_seed(1319)
    sam = (torch.randn(256,1024,generator=g)*0.125).bfloat16()
    view("sam_features",np.uint16)[:] = sam.view(torch.uint16).numpy()
    start = perf_counter()
    assert fn(arena,len(arena)) == 0
    print(f"Generated CLIP ({layers} layers): {perf_counter()-start:.3f}s")
    start = perf_counter()
    with torch.inference_mode():
        positioned,oracle = torch_clip(torch,tensor,sam,layers)
    print(f"PyTorch CLIP ({layers} layers): {perf_counter()-start:.3f}s (includes tensor reads)")
    np.testing.assert_array_equal(view("positioned",np.uint16),positioned.view(torch.uint16).numpy())
    delta = fp32(view("clip_with_class",np.uint16)).astype(np.float64)-oracle.float().numpy()
    maximum, rmse = np.abs(delta).max(), np.sqrt(np.mean(delta**2))
    print(f"CLIP ({layers} layers): max_abs={maximum:.9g} rmse={rmse:.9g}")
    assert maximum <= (0.5 if layers == 24 else 0.0625)
    assert rmse <= (0.025 if layers == 24 else 0.004)
