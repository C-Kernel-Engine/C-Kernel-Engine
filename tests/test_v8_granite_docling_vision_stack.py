"""Generated twelve-layer Granite Docling V2 encoder and retained DeepStack taps."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_granite_docling_encoder import build as build_block, weight_shapes
from tests.test_v8_unlimited_ocr_clip import bits,fp32
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.granite_docling_encoder_v8 import granite_docling_vision_stack_circuit


VISION = "model.vision_model."
TAPS = (3,7,10)


def build(folder, geometry, weights):
    rows,width,heads,inner = geometry
    graph,dtypes = granite_docling_vision_stack_circuit(*geometry)
    arrays = {name: fp32(v) if "layer_norm" in name or "post_layernorm" in name else v
              for name,v in weights.items()}
    return compile_checked_weight_graph(
        folder,graph,arrays,{name: (list(v.shape),"F32" if v.dtype == np.float32 else "BF16")
                             for name,v in arrays.items()},
        source_config={"num_layers": 1,"embed_dim": width,"head_dim": width//heads,"intermediate_size": inner,
                       "num_heads": heads,"num_kv_heads": heads,"context_length": rows,"max_seq_len": rows,
                       "activation_buffer_dtypes": dtypes},
    )


def test_generated_stack_retains_taps_before_final_norm(tmp_path):
    weights = {}
    for layer in range(12):
        stem = f"{VISION}encoder.layers.{layer}."
        weights.update({stem+name: np.zeros(shape,np.uint16) for name,shape in weight_shapes(4,6).items()})
        weights[stem+"mlp.fc2.bias"] = bits([layer+1,0,0,-layer-1])
    weights[VISION+"post_layernorm.weight"] = bits(np.zeros(4))
    weights[VISION+"post_layernorm.bias"] = bits([1,4,2,-2])
    fn,arena,view,_ = build(tmp_path,(3,4,2,6),weights)
    src = np.arange(12).reshape(3,4) / 4
    view("hidden",np.uint16)[:] = bits(src)
    assert fn(arena,len(arena)) == 0
    for layer in range(12):
        src = fp32(bits(src+np.array([layer+1,0,0,-layer-1])))
        name = "output" if layer == 0 else f"layer_{layer}__output"
        np.testing.assert_array_equal(view(name,np.uint16),bits(src))
    np.testing.assert_array_equal(view("final",np.uint16),bits([[1,4,2,-2]]*3))


def encoder_payload(root):
    header = (root/"header.json").read_bytes()
    assert hashlib.sha256(header).hexdigest() == "c48e64ec689753df61a785f998a9d03c2db68c91ba8959a81d42c0560038eeb5"
    data = (root/"vision-encoder-all.bf16").read_bytes()
    assert hashlib.sha256(data).hexdigest() == "f734ac5f14c189bea4f5521370276c0c47a5138967accdf0926bcf9b74361357"
    tensors = {}
    for name,entry in json.loads(header).items():
        if not name.startswith((VISION+"encoder.layers.",VISION+"post_layernorm.")):
            continue
        start,end = (off-916946436 for off in entry["data_offsets"])
        assert entry["dtype"] == "BF16" and 0 <= start < end <= len(data)
        tensors[name] = np.frombuffer(data[start:end],dtype="<u2").astype(np.uint16).reshape(entry["shape"])
    assert len(tensors) == 194
    return tensors


def test_released_vision_stack_retains_deepstack_taps(tmp_path):
    root = os.environ.get("CK_GRANITE_DOCLING_ENCODER_ASSETS")
    if not root:
        pytest.skip("optional full Granite Docling vision weights not configured")
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend,sdpa_kernel

    weights = encoder_payload(Path(root))
    params = {name: torch.from_numpy(v).view(torch.bfloat16) for name,v in weights.items()}

    def norm(src, name):
        return F.layer_norm(src,(768,),params[name+".weight"],params[name+".bias"],1e-6)

    def project(src, name):
        return F.linear(src,params[name+".weight"],params[name+".bias"])

    src = (torch.randn(1024,768,generator=torch.Generator().manual_seed(1388))*0.25).bfloat16()
    reference, hidden = {}, src
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for layer in range(12):
            stem = f"{VISION}encoder.layers.{layer}."
            n = norm(hidden,stem+"layer_norm1")
            q,k,v = (project(n,stem+f"self_attn.{p}_proj").reshape(1024,12,64).transpose(0,1)
                     for p in ("q","k","v"))
            ctx = F.scaled_dot_product_attention(q[None],k[None],v[None])[0].transpose(0,1).reshape(1024,768)
            post = hidden + project(ctx,stem+"self_attn.out_proj")
            up = project(norm(post,stem+"layer_norm2"),stem+"mlp.fc1")
            hidden = post + project(F.gelu(up,approximate="tanh"),stem+"mlp.fc2")
            reference["output" if layer == 0 else f"layer_{layer}__output"] = hidden
        reference["final"] = norm(hidden,VISION+"post_layernorm")

    fn,arena,view,_ = build(tmp_path,(1024,768,12,3072),weights)
    view("hidden",np.uint16)[:] = src.view(torch.uint16).numpy()
    assert fn(arena,len(arena)) == 0
    def statistics(observed, expected):
        delta = fp32(observed).astype(np.float64)-expected.float().numpy()
        maximum, rmse = np.abs(delta).max(),np.sqrt(np.mean(delta**2))
        return maximum,rmse

    errors = []
    first = None
    for index,(name,x) in enumerate(reference.items()):
        maximum,rmse = statistics(view(name,np.uint16),x)
        print(f"{name}: max_abs={maximum:.9g}, rmse={rmse:.9g}")
        if index in TAPS or name == "final":
            errors.append((name,maximum,rmse))
        if name != "final" and first is None and (maximum > 0.5 or rmse > 0.03):
            first = index
    if first is not None:
        names = list(reference)
        folder = tmp_path/"same-input"
        folder.mkdir()
        stem = f"{VISION}encoder.layers.{first}."
        local = {name[len(stem):]: v for name,v in weights.items() if name.startswith(stem)}
        native,local_arena,local_view,_ = build_block(folder,(1024,768,12,3072),local,layer=first)
        expected_input = src if first == 0 else reference[names[first-1]]
        local_view("hidden",np.uint16)[:] = expected_input.view(torch.uint16).numpy()
        assert native(local_arena,len(local_arena)) == 0
        peak,rms = statistics(local_view("output",np.uint16),reference[names[first]])
        print(f"first failing layer {first}, exact reference input: max_abs={peak:.9g}, rmse={rms:.9g}")
    assert all(peak <= 0.5 and rmse <= 0.03 for _,peak,rmse in errors), errors
