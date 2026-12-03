"""Exercise fixed-tile patch and position embeddings with released BF16 weights."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_unlimited_ocr_clip import bits, fp32
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.granite_docling_embeddings_v8 import granite_docling_vision_embeddings_circuit


def build(folder, tile, patch, weights, bias, position):
    width, k = weights.shape
    graph = granite_docling_vision_embeddings_circuit(tile, patch, width)
    stem = "model.vision_model.embeddings"
    values = {f"{stem}.patch_embedding.weight": weights, f"{stem}.patch_embedding.bias": bias,
              f"{stem}.position_embedding.weight": position}
    return compile_checked_weight_graph(
        folder, graph, values, {name: (list(x.shape), "BF16") for name, x in values.items()},
        source_config={"num_layers": 1, "embed_dim": width, "head_dim": width,
                       "intermediate_size": k, "num_heads": 1, "num_kv_heads": 1,
                       "context_length": len(position), "max_seq_len": len(position),
                       "activation_buffer_dtypes": dict.fromkeys(graph["activation_buffers"], "bf16")},
    )


def test_generated_patch_embedding_preserves_chw_patch_and_raster_order(tmp_path):
    tile, patch = 80, 4
    src = np.arange(tile*tile*3).reshape(tile,tile,3) % 127
    patches = np.array([src[y:y+patch,x:x+patch].transpose(2,0,1).ravel()
                        for y in range(0,tile,patch) for x in range(0,tile,patch)])
    weight = np.zeros((2,3*patch**2), np.float32)
    weight[0,1] = 1
    weight[1,patch**2+patch] = 1
    bias = np.array([0.25,-0.5],np.float32)
    position = (np.arange(len(patches)*2).reshape(-1,2) % 7 - 3) / 8
    fn,arena,view,_ = build(tmp_path,tile,patch,bits(weight),bits(bias),bits(position))
    view("pixels",np.uint16)[:] = bits(src.reshape(-1,3))
    assert fn(arena,len(arena)) == 0
    np.testing.assert_array_equal(view("patches",np.uint16),bits(patches))
    projected = bits(patches @ weight.T + bias)
    expected = bits(fp32(projected) + position)
    np.testing.assert_array_equal(view("positioned",np.uint16),expected)
    view("pixels",np.uint16)[-1,-1] = 0x7f80
    assert fn(arena,len(arena)) != 0
    np.testing.assert_array_equal(view("positioned",np.uint16),expected)


def ingress_payload(root):
    raw = (Path(root) / "vision-ingress.bf16").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "07e8e6a9dfff1a7e77d2cea8b7f01f96865307b6ba72179e92b6f885ec33bd49"
    bias, weight, position = np.split(np.frombuffer(raw,dtype="<u2").astype(np.uint16),[768,768+768*768])
    weight,position = weight.reshape(768,768),position.reshape(1024,768)
    return bias,weight,position


def receipt_tile_pixels():
    from PIL import Image

    image = Path(__file__).parent / "fixtures" / "nano_vl_ocr" / "receipt.png"
    assert hashlib.sha256(image.read_bytes()).hexdigest() == (
        "2cf2ae8302dc14d80a0641a4c0121c0020745636fa1f323b9ca6b9f52cfd70fb"
    )
    # A fixed prepared tile using checkpoint normalization, not the page tiling policy.
    with Image.open(image) as source:
        pixels = np.asarray(source.convert("RGB").resize((512,512),Image.Resampling.BICUBIC))
    mean = np.array([0.48145466,0.4578275,0.40821073],np.float32)
    std = np.array([0.26862954,0.26130258,0.27577711],np.float32)
    return (pixels.astype(np.float32)*np.float32(1/255)-mean)/std


def prepared_receipt_tile(torch):
    return torch.from_numpy(receipt_tile_pixels()).bfloat16()


def test_released_patch_embeddings_on_single_receipt_tile(tmp_path):
    root = os.environ.get("CK_GRANITE_DOCLING_CONNECTOR_ASSETS")
    if not root:
        pytest.skip("optional pinned Docling vision ingress weights not configured")
    torch = pytest.importorskip("torch")
    bias,weight,position = ingress_payload(root)
    src = prepared_receipt_tile(torch)
    param = lambda array: torch.from_numpy(array).view(torch.bfloat16)
    chw = src.permute(2,0,1).contiguous()[None]
    projected = torch.nn.functional.conv2d(chw,param(weight).reshape(768,3,16,16),param(bias),
                                           stride=16).flatten(2).transpose(1,2)[0]
    expected = (projected+param(position)).float().numpy()
    fn,arena,view,_ = build(tmp_path,512,16,weight,bias,position)
    view("pixels",np.uint16)[:] = src.reshape(-1,3).view(torch.uint16).numpy()
    assert fn(arena,len(arena)) == 0
    packed = src.reshape(32,16,32,16,3).permute(0,2,4,1,3).reshape(1024,768)
    np.testing.assert_array_equal(view("patches",np.uint16),packed.view(torch.uint16).numpy())
    actual = fp32(view("positioned",np.uint16))
    delta = actual.astype(np.float64)-expected
    print(f"positioned: max_abs={np.abs(delta).max():.9g}, rmse={np.sqrt(np.mean(delta**2)):.9g}")
    np.testing.assert_allclose(actual,expected,rtol=0.015625,atol=0.002)
