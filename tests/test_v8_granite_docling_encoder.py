"""Generated Granite Docling V2 vision encoder block."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_unlimited_ocr_clip import bits, fp32
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.granite_docling_encoder_v8 import granite_docling_vision_block_circuit


def weight_shapes(width, inner):
    result = {}
    for name in ("layer_norm1", "layer_norm2"):
        result.update({name+".bias": (width,), name+".weight": (width,)})
    for name, cout, cin in [
        ("mlp.fc1", inner, width), ("mlp.fc2", width, inner),
        *((f"self_attn.{port}_proj", width, width) for port in ("k","out","q","v")),
    ]:
        result.update({name+".bias": (cout,), name+".weight": (cout,cin)})
    return result


def build(folder, shape, weights, layer=0, **policy):
    rows,width,heads,inner = shape
    graph,dtypes = granite_docling_vision_block_circuit(*shape,layer=layer)
    payload = {f"model.vision_model.encoder.layers.{layer}."+name:
               fp32(x) if name.startswith("layer_norm") else x for name,x in weights.items()}
    return compile_checked_weight_graph(
        folder, graph, payload,
        {name: (list(x.shape),"F32" if x.dtype == np.float32 else "BF16") for name,x in payload.items()},
        source_config={"num_layers": 1,"embed_dim": width,"head_dim": width//heads,"intermediate_size": inner,
                       "num_heads": heads,"num_kv_heads": heads,"context_length": rows,"max_seq_len": rows,
                       "activation_buffer_dtypes": dtypes},
        **policy,
    )


def test_generated_block_keeps_both_residuals(tmp_path):
    weights = {name: np.zeros(shape,np.uint16) for name,shape in weight_shapes(4,8).items()}
    weights["self_attn.v_proj.bias"] = bits([1,2,3,4])
    weights["self_attn.out_proj.weight"] = bits(np.eye(4))
    weights["mlp.fc2.bias"] = bits([-1,1,-1,1])
    src = np.arange(12).reshape(3,4) / 4
    fn,arena,view,_ = build(tmp_path,(3,4,2,8),weights)
    view("hidden",np.uint16)[:] = bits(src)
    assert fn(arena,len(arena)) == 0
    expected = bits(src + np.array([0,3,2,5]))
    np.testing.assert_array_equal(view("output",np.uint16), expected)
    view("hidden",np.uint16)[-1,-1] = 0x7f80
    assert fn(arena,len(arena)) != 0
    np.testing.assert_array_equal(view("output",np.uint16), expected)


def test_generated_online_attention_rounds_numerator_and_carries_tail(tmp_path, monkeypatch):
    rows, width = 513, 4
    weights = {name: np.zeros(shape,np.uint16) for name,shape in weight_shapes(width,8).items()}
    weights["layer_norm1.weight"] = bits(np.ones(width))
    for name in ("q","k","v"):
        weights[f"self_attn.{name}_proj.weight"] = bits(np.eye(width))
    rng = np.random.default_rng(171)
    monkeypatch.setenv("CK_THREADPOOL_CAPACITY","4")
    fn,arena,view,lib = build(tmp_path,(rows,width,1,8),weights,
                             extra_exports=("ck_set_num_threads",))
    view("hidden",np.uint16)[:] = bits(rng.normal(size=(rows,width)))
    lib.ck_set_num_threads(1)
    assert fn(arena,len(arena)) == 0
    serial_context = view("context_f32",np.float32).copy()
    serial_output = view("output",np.uint16).copy()
    lib.ck_set_num_threads(4)
    assert fn(arena,len(arena)) == 0
    np.testing.assert_array_equal(view("context_f32",np.float32),serial_context)
    np.testing.assert_array_equal(view("output",np.uint16),serial_output)
    q,k,v = (fp32(view(name,np.uint16)).astype(np.float64) for name in ("query","key","value"))
    scores = (q @ k.T * 0.5).astype(np.float32)
    first, tail = scores[:,:512], scores[:,512:]
    old_max = first.max(axis=1,keepdims=True)
    maximum = np.maximum(old_max,tail)
    e0, e1 = np.exp(first-old_max), np.exp(tail-maximum)
    carry = np.exp(old_max-maximum)
    denom = e0.sum(axis=1,keepdims=True)*carry + e1
    numerator = (fp32(bits(e0)) @ v[:512]).astype(np.float32)*carry
    numerator += (fp32(bits(e1)) @ v[512:]).astype(np.float32)
    expected = fp32(bits(numerator/denom))
    actual = fp32(view("context",np.uint16))
    np.testing.assert_allclose(actual,expected,rtol=0.008,atol=2e-5)
    eager = bits(((e0 @ v[:512])*carry + e1 @ v[512:])/denom)
    assert np.count_nonzero(bits(expected) != eager) > 100
    assert np.count_nonzero(bits(actual) != bits(expected)) < 20


def test_released_vision_block_zero_on_identical_inputs(tmp_path):
    root = os.environ.get("CK_GRANITE_DOCLING_CONNECTOR_ASSETS")
    if not root:
        pytest.skip("optional Granite Docling block-zero weights not configured")
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    raw = (Path(root)/"vision-block-0.bf16").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "7b690817cd452c528f968bf11988045c6b4df22c2cfbca4372eea09d84449f9f"
    blob = np.frombuffer(raw,dtype="<u2").astype(np.uint16)
    weights, offset = {}, 0
    for name,shape in weight_shapes(768,3072).items():
        count = int(np.prod(shape))
        weights[name] = blob[offset:offset+count].reshape(shape)
        offset += count
    assert offset == len(blob)

    def param(name):
        return torch.from_numpy(weights[name]).view(torch.bfloat16)

    def norm(src, name):
        return F.layer_norm(src,(768,),param(name+".weight"),param(name+".bias"),1e-6)

    def project(src, name):
        return F.linear(src,param(name+".weight"),param(name+".bias"))

    gen = torch.Generator().manual_seed(1388)
    x = (torch.randn(1024,768,generator=gen)*0.25).bfloat16()
    normal = norm(x,"layer_norm1")
    q,k,v = (project(normal,f"self_attn.{port}_proj").reshape(1024,12,64).transpose(0,1)
             for port in ("q","k","v"))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        ctx = F.scaled_dot_product_attention(q[None],k[None],v[None])[0].transpose(0,1).reshape(1024,768)
    post = x + project(ctx,"self_attn.out_proj")
    expected = post + project(F.gelu(project(norm(post,"layer_norm2"),"mlp.fc1"),approximate="tanh"),"mlp.fc2")
    fn,arena,view,_ = build(tmp_path,(1024,768,12,3072),weights)
    view("hidden",np.uint16)[:] = x.view(torch.uint16).numpy()
    assert fn(arena,len(arena)) == 0
    for name,reference in (("attention_norm",normal),("context",ctx),("post_attention",post),("output",expected)):
        delta = fp32(view(name,np.uint16)).astype(np.float64) - reference.float().numpy()
        maximum, rmse = np.abs(delta).max(), np.sqrt(np.mean(delta**2))
        print(f"{name}: max_abs={maximum:.9g}, rmse={rmse:.9g}")
        assert np.isfinite(delta).all()
    assert maximum <= 0.125 and rmse <= 0.01
