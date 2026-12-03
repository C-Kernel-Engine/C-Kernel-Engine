"""Generated twelve-layer Granite Docling V2 encoder and retained DeepStack taps."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from tests.test_v8_granite_docling_encoder import build as build_block, weight_shapes
from tests.test_v8_granite_docling_embeddings import ingress_payload, prepared_receipt_tile
from tests.test_v8_granite_docling_full_connector import build as build_connector, connector_reference
from tests.test_v8_unlimited_ocr_clip import bits,fp32
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.granite_docling_encoder_v8 import (
    granite_docling_image_encoder_circuit, granite_docling_image_prefix_circuit, granite_docling_vision_stack_circuit,
)


VISION = "model.vision_model."
TAPS = (3,7,10)


def build(folder, geometry, weights, tile_patch=None, route=None):
    rows,width,heads,inner = geometry
    if route is not None:
        graph,dtypes = granite_docling_image_prefix_circuit(route,*tile_patch,width,heads,inner)
    elif tile_patch is None:
        graph,dtypes = granite_docling_vision_stack_circuit(*geometry)
    else:
        graph,dtypes = granite_docling_image_encoder_circuit(*tile_patch,width,heads,inner)
        assert graph["activation_buffers"]["positioned"]["shape"] == [rows,width]
    arrays = {name: fp32(v) if v.dtype == np.uint16 and (
                  "layer_norm" in name or "post_layernorm" in name) else v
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


@pytest.mark.parametrize("kind", ["seeded-features","receipt-tile","receipt-coarse"])
def test_released_vision_stack_retains_deepstack_taps(tmp_path,kind):
    root = os.environ.get("CK_GRANITE_DOCLING_ENCODER_ASSETS")
    if not root:
        pytest.skip("optional full Granite Docling vision weights not configured")
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend,sdpa_kernel

    weights = encoder_payload(Path(root))
    image = kind != "seeded-features"
    route = "coarse" if kind == "receipt-coarse" else None
    pixels = prepared_receipt_tile(torch) if image else None
    if image:
        bias,weight,position = ingress_payload(root)
        weights.update({VISION+"embeddings.patch_embedding.bias": bias,
                        VISION+"embeddings.patch_embedding.weight": weight,
                        VISION+"embeddings.position_embedding.weight": position})
    if route is not None:
        connector_weights,connector_oracle = connector_reference(torch,root,route)
        weights.update(connector_weights)
    fn,arena,view,_ = build(tmp_path,(1024,768,12,3072),weights,(512,16) if image else None,route)
    params = {name: torch.from_numpy(v).view(torch.bfloat16) for name,v in weights.items()}

    def norm(src, name):
        return F.layer_norm(src,(768,),params[name+".weight"],params[name+".bias"],1e-6)

    def project(src, name):
        return F.linear(src,params[name+".weight"],params[name+".bias"])

    def reference_block(hidden, layer):
        stem = f"{VISION}encoder.layers.{layer}."
        normal = norm(hidden,stem+"layer_norm1")
        q,k,v = (project(normal,stem+f"self_attn.{p}_proj") for p in ("q","k","v"))
        heads = [a.reshape(1024,12,64).transpose(0,1)[None] for a in (q,k,v)]
        ctx = F.scaled_dot_product_attention(*heads)[0].transpose(0,1).reshape(1024,768)
        projected = project(ctx,stem+"self_attn.out_proj")
        post = hidden + projected
        ffn = norm(post,stem+"layer_norm2")
        up = project(ffn,stem+"mlp.fc1")
        activated = F.gelu(up,approximate="tanh")
        down = project(activated,stem+"mlp.fc2")
        return {"attention_norm": normal,"query": q,"key": k,"value": v,"context": ctx,
                "attention_out": projected,"post_attention": post,"ffn_norm": ffn,
                "up": up,"activated": activated,"down": down,"output": post+down}

    src = None if image else (torch.randn(1024,768,generator=torch.Generator().manual_seed(1388))*0.25).bfloat16()
    reference = {}
    start = perf_counter()
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if image:
            stem = VISION+"embeddings."
            conv = F.conv2d(pixels.permute(2,0,1).contiguous()[None],
                            params[stem+"patch_embedding.weight"].reshape(768,3,16,16),
                            params[stem+"patch_embedding.bias"],stride=16)
            src = conv.flatten(2).transpose(1,2)[0] + params[stem+"position_embedding.weight"]
        hidden = src
        for layer in range(12):
            hidden = reference_block(hidden,layer)["output"]
            reference["output" if layer == 0 else f"layer_{layer}__output"] = hidden
        reference["final"] = norm(hidden,VISION+"post_layernorm")
        if route is not None:
            connector_inputs = [reference["final"],*[reference[f"layer_{i}__output"] for i in TAPS]]
            connected = connector_oracle(connector_inputs)
    elapsed_torch = perf_counter()-start

    if image:
        view("pixels",np.uint16)[:] = pixels.reshape(-1,3).view(torch.uint16).numpy()
    else:
        view("hidden",np.uint16)[:] = src.view(torch.uint16).numpy()
    start = perf_counter()
    assert fn(arena,len(arena)) == 0
    print(f"generated vision {perf_counter()-start:.3f}s; PyTorch CPU {elapsed_torch:.3f}s",flush=True)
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
    if route is not None:
        connector_errors = []
        for name,result in connected.items():
            peak,rms = statistics(view("bridge__"+name,np.uint16),result)
            print(f"connected {route} {name}: max_abs={peak:.9g}, rmse={rms:.9g}")
            connector_errors.append((name,peak,rms))
        if any(peak > 0.25 or rms > 0.015 for _,peak,rms in connector_errors):
            folder = tmp_path/"connector-same-input"
            folder.mkdir()
            run,buf,ports,_ = build_connector(folder,route,(32,32,768,1024),connector_weights)
            for name,source in zip(("encoder_final","tap_0","tap_1","tap_2"),connector_inputs):
                ports(name,np.uint16)[:] = source.view(torch.uint16).numpy()
            assert run(buf,len(buf)) == 0
            for name,result in connected.items():
                peak,rms = statistics(ports(name,np.uint16),result)
                print(f"connector on exact reference inputs {name}: max_abs={peak:.9g}, rmse={rms:.9g}")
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
        with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            boundaries = reference_block(expected_input,first)
        for name,value in boundaries.items():
            native = fp32(local_view(name,np.uint16))
            expected = value.float().numpy()
            delta = np.abs(native.astype(np.float64)-expected)
            where = np.unravel_index(int(delta.argmax()),delta.shape)
            print(f"layer {first} {name}: max={delta[where]:.9g}, "
                  f"rmse={np.sqrt(np.mean(delta**2)):.9g}, index={where}, "
                  f"CKE={native[where]:.9g}, ref={expected[where]:.9g}")
    failures = [("encoder", name,peak,rmse) for name,peak,rmse in errors
                if peak > 0.5 or rmse > 0.03 or not np.isfinite(peak)]
    if route is not None:
        failures.extend(("connector",name,peak,rmse) for name,peak,rmse in connector_errors
                        if peak > 0.25 or rmse > 0.015 or not np.isfinite(peak))
    assert not failures, failures
