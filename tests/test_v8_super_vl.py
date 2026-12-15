"""Super-VL projector tests start at register-free RADIO features."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.nemotron_vl_checked_v8 import (
    FINAL_NORM,
    SUPER_VL_REVISION,
    CompiledSuperProjector,
    compile_super_input,
    projector_patch_indices,
    validate_super_config,
)


def config():
    return {
        "model_type": "nemotron_h_omni",
        "dtype": "bfloat16",
        "force_image_size": 512,
        "patch_size": 16,
        "downsample_ratio": 0.5,
        "ps_version": "v2",
        "vit_hidden_size": 1280,
        "projector_hidden_size": 20480,
        "img_context_token_id": 18,
        "vision_config": {
            "model_type": "radio",
            "patch_size": 16,
            "hidden_size": 1280,
            "layer_norm_eps": 1e-6,
            "dtype": "bfloat16",
        },
        "llm_config": {
            "model_type": "nemotron_h",
            "hidden_size": 4096,
            "num_nextn_predict_layers": 1,
            "dtype": "bfloat16",
        },
    }


def test_mtp_norm_contract(tmp_path):
    for bad in (0, True, 2):
        cfg = config()
        cfg["llm_config"]["num_nextn_predict_layers"] = bad
        with pytest.raises(ValueError):
            validate_super_config(cfg)
    with pytest.raises(ValueError):
        validate_super_config(
            dict(config(), quantization_config={"quant_algo": "NVFP4"})
        )
    with pytest.raises(ValueError):
        compile_super_input(tmp_path, config(), {})
    weights = {
        FINAL_NORM + ".weight": np.full(1280, 0x4000, np.uint16),
        FINAL_NORM + ".bias": np.full(1280, 0x3F80, np.uint16),
    }
    run, arena, view, _ = compile_super_input(tmp_path, config(), weights)
    view("indices", np.int32)[:] = projector_patch_indices()
    patches = view("patches", np.uint16)
    patches[:, :640], patches[:, 640:] = 0, 0x4000
    patches[32] = 0
    assert run(arena, len(arena)) == 0
    output = view("packed", np.uint16)
    assert np.all(output[2] == 0x3F80)
    assert np.all(output[0, :640] == 0xBF80)
    assert np.all(output[0, 640:] == 0x4040)


def test_released_super_projector(tmp_path):
    folder = os.getenv("CK_SUPER_VL_PROJECTOR")
    if not folder:
        pytest.skip("requires pinned Super-VL projector assets")
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    root = Path(folder)
    if (root / "rev").exists():
        assert (root / "rev").read_text().strip() == SUPER_VL_REVISION
    cfg = json.loads((root / "config.json").read_text())
    weights = load_projector(root, torch)
    projector = CompiledSuperProjector(tmp_path, cfg, weights)
    features = torch.randn(
        (1024, 1280), generator=torch.Generator().manual_seed(1645)
    ).bfloat16()
    native = projector(features.view(torch.uint16).numpy())
    assert native.shape == (256, 4096)
    expected = reference_projector(features, weights, torch, F)
    delta, rel = compare(native, expected, torch)
    assert rel < 0.001
    assert delta.square().mean().sqrt() < 0.01
    assert delta.max() <= 1.0


def load_projector(root, torch):
    shapes = {
        FINAL_NORM + ".weight": (1280,),
        FINAL_NORM + ".bias": (1280,),
        "mlp1.0.weight": (5120,),
        "mlp1.1.weight": (20480, 5120),
        "mlp1.3.weight": (4096, 20480),
    }
    if (root / "mlp1.0.weight.bin").exists():
        weights = {
            k: np.fromfile(root / (k + ".bin"), dtype="<u2").reshape(shape)
            for k, shape in shapes.items()
        }
    else:
        from safetensors import safe_open

        index = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        weights = {}
        for key, shape in shapes.items():
            shard = index[key]
            assert Path(shard).name == shard and shard.endswith(".safetensors")
            with safe_open(root / shard, framework="pt", device="cpu") as f:
                tensor = f.get_tensor(key)
                assert tensor.dtype == torch.bfloat16 and tuple(tensor.shape) == shape
                weights[key] = tensor.view(torch.uint16).numpy()
    digest = hashlib.sha256()
    for key in sorted(weights):
        digest.update(weights[key])
    assert (
        digest.hexdigest()
        == "00007f3be10ac708bf468aa492de4a8049cb2ac494aac6fd6112c7b6f4b11acc"
    )
    return weights


def reference_projector(features, weights, torch, F):
    params = {k: torch.from_numpy(v).view(torch.bfloat16) for k, v in weights.items()}
    normalized = F.layer_norm(
        features,
        (1280,),
        params[FINAL_NORM + ".weight"],
        params[FINAL_NORM + ".bias"],
        1e-6,
    )
    packed = (
        normalized.reshape(16, 2, 16, 2, 1280)
        .permute(0, 2, 1, 3, 4)
        .reshape(256, 5120)
        .float()
    )
    norm = (
        packed
        * torch.rsqrt(packed.square().mean(dim=-1, keepdim=True) + 1e-5)
        * params["mlp1.0.weight"]
    ).bfloat16()
    hidden = F.linear(norm, params["mlp1.1.weight"]).relu().square()
    return F.linear(hidden, params["mlp1.3.weight"]).float()


def compare(native, expected, torch):
    actual = torch.from_numpy(native).view(torch.bfloat16).float()
    delta = (actual - expected).abs()
    rel = delta.norm() / expected.norm()
    print(
        "peak",
        delta.max().item(),
        "rmse",
        delta.square().mean().sqrt().item(),
        "relative_l2",
        rel.item(),
    )
    assert torch.isfinite(actual).all()
    return delta, rel


def test_super_positions_and_topology(tmp_path):
    from version.v8.scripts.nemotron_radio_checked_v8 import (
        CompiledSuperRadioEncoder,
        super_positions,
    )

    with pytest.raises(ValueError, match="topology"):
        CompiledSuperRadioEncoder(tmp_path, config(), None)
    with pytest.raises(ValueError, match="grid"):
        super_positions(np.empty((128, 128, 1280), np.uint16))
    # A ramp distinguishes the half-pixel grid from aligned corners.
    ramp = np.arange(128, dtype=np.float32).reshape(128, 1, 1)
    bits = (ramp.view(np.uint32) >> 16).astype(np.uint16)
    grid = np.broadcast_to(bits, (128, 128, 1280)).reshape(1, 16384, 1280)
    result = super_positions(grid).reshape(32, 32, 1280)
    np.testing.assert_array_equal(result[:, 0, 0], np.arange(32) * 4 + 1.5)


def test_released_super_image_prefix(tmp_path):
    """Use a fixed RGB tile and compare all 32 FP32 blocks before BF16 projection."""
    from version.v8.scripts.nemotron_radio_checked_v8 import (
        RADIO,
        CompiledSuperVisionPrefix,
    )

    folder = os.getenv("CK_SUPER_VL_RADIO")
    if not folder:
        pytest.skip("requires pinned Super-VL RADIO and projector tensors")
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    root = Path(folder)
    cfg = json.loads((root / "config.json").read_text())
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    tensors = {}
    digest = hashlib.sha256()
    for key in sorted(index):
        if not key.startswith(RADIO) or "video" in key:
            continue
        shard = index[key]
        assert Path(shard).name == shard and shard.endswith(".safetensors")
        path = root / (key + ".bin")
        if path.exists():
            header = root / (shard + ".head")
            meta = json.loads(header.read_bytes()[8:])[key]
            assert meta["dtype"] == "BF16"
            value = np.fromfile(path, dtype="<u2").reshape(meta["shape"])
        else:
            from safetensors import safe_open

            with safe_open(root / shard, framework="pt", device="cpu") as f:
                tensor = f.get_tensor(key)
                assert tensor.dtype == torch.bfloat16
                value = tensor.view(torch.uint16).numpy()
        tensors[key] = value
        digest.update(value)
    assert len(tensors) == 387
    assert (
        digest.hexdigest()
        == "41a975726755190782ab3487a0b7ff12623c2dd143e7cf494701693d448e60e0"
    )
    weights = load_projector(root, torch)
    tensors.update(weights)
    encoder = CompiledSuperVisionPrefix(tmp_path, cfg, tensors.__getitem__)
    y, x = np.indices((512, 512))
    rgb = np.stack([x // 2, y // 2, ((x // 64 + y // 64) % 2) * 255], axis=-1).astype(
        np.uint8
    )

    def weight(name):
        return torch.from_numpy(tensors[RADIO + name]).view(torch.bfloat16).float()

    vision = cfg["vision_config"]
    image = (
        torch.from_numpy(rgb).float() / 255 - torch.tensor(vision["norm_mean"])
    ) / torch.tensor(vision["norm_std"])
    patch = F.unfold(image.bfloat16().float().permute(2, 0, 1)[None], 16, stride=16)[
        0
    ].T
    hidden = F.linear(patch, weight("patch_generator.embedder.weight"))
    grid = (
        weight("patch_generator.pos_embed")
        .reshape(1, 128, 128, 1280)
        .permute(0, 3, 1, 2)
    )
    pos = F.interpolate(grid, size=(32, 32), mode="bilinear", align_corners=False)
    hidden = torch.cat(
        [weight("patch_generator.cls_token.token"), hidden + pos.flatten(2)[0].T]
    )

    def compare_layer(i, actual):
        nonlocal hidden

        def params(name):
            return [
                weight(f"blocks.{i}.{name}.{suffix}") for suffix in ("weight", "bias")
            ]

        normal = F.layer_norm(hidden, (1280,), *params("norm1"), 1e-6)
        qkv = F.linear(normal, *params("attn.qkv")).reshape(1034, 3, 16, 80)
        ctx = F.scaled_dot_product_attention(*qkv.permute(1, 2, 0, 3).unbind())
        hidden = hidden + F.linear(
            ctx.transpose(0, 1).reshape(1034, 1280), *params("attn.proj")
        )
        normal = F.layer_norm(hidden, (1280,), *params("norm2"), 1e-6)
        hidden = hidden + F.linear(
            F.gelu(F.linear(normal, *params("mlp.fc1"))), *params("mlp.fc2")
        )
        rel = (torch.from_numpy(actual) - hidden).norm() / hidden.norm()
        print("block", i, "relative_l2", rel.item(), flush=True)
        assert rel < 0.001

    native = encoder(rgb, checkpoint=compare_layer)
    assert native.shape == (256, 4096)
    expected = reference_projector(hidden[10:].bfloat16(), weights, torch, F)
    delta, rel = compare(native, expected, torch)
    assert rel < 0.01
    assert delta.square().mean().sqrt() < 0.1
