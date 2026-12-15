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
    projector = CompiledSuperProjector(tmp_path, cfg, weights)
    features = torch.randn(
        (1024, 1280), generator=torch.Generator().manual_seed(1645)
    ).bfloat16()
    native = projector(features.view(torch.uint16).numpy())
    assert native.shape == (256, 4096)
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
    expected = F.linear(hidden, params["mlp1.3.weight"]).float()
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
    assert rel < 0.001
    assert delta.square().mean().sqrt() < 0.01
    assert delta.max() <= 1.0
