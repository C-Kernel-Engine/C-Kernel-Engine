"""Exercise released adapter factors through a generated FP32 projection."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.training.lora_inference_projection import build_projection


TARGETS = ("layers.0.linear_attn.in_proj_a", "layers.3.self_attn.q_proj")
BASE_SHARD = "model.safetensors-00001-of-00001.safetensors"
BASE_SHA256 = "928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d"
ADAPTER_SHA256 = "ae1d0cd1ac3edec6df0a519a3ad18f1c382099032d493f8f98c96a80cfebb4c7"


def check_projection(torch, tmp_path, base, left, right, gain):
    rows, width = 3, base.shape[1]
    graph, config, declarations = build_projection(rows, width, base.shape[0], left.shape[0])
    weights = {
        "base.weight": base.numpy(), "adapter_hidden.weight": left.numpy(), "adapter_output.weight": right.numpy(),
    }
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, weights, declarations, source_config=config,
    )
    hidden = torch.randn(rows, width, generator=torch.Generator().manual_seed(1546))
    view("input")[:] = hidden.numpy()
    view("gain")[:] = gain
    reference = hidden @ base.T + ((hidden @ left.T) @ right.T) * gain
    assert run(arena, len(arena)) == 0
    output = view("output")
    print(f"projection max error: {np.max(np.abs(output - reference.numpy())):.8g}")
    np.testing.assert_allclose(output, reference.numpy(), atol=2e-5, rtol=2e-6)
    np.testing.assert_allclose(view("adapter_hidden"), (hidden @ left.T).numpy(), atol=2e-5, rtol=2e-6)
    adapted = output.copy()
    view("gain")[:] = 0
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output, view("base"))
    assert not np.array_equal(output, adapted)
    view("gain")[:] = gain
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output, adapted)


def test_factored_lora_projection_synthetic(tmp_path):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(73)
    base, left, right = (torch.randn(shape, generator=rng) for shape in ((13, 7), (4, 7), (13, 4)))
    check_projection(torch, tmp_path, base, left, right, 1.5)


@pytest.fixture(scope="module")
def released_assets():
    base_path = os.environ.get("CK_STRANDS_BASE")
    adapter_path = os.environ.get("CK_STRANDS_ADAPTER")
    if base_path is None and adapter_path is None:
        pytest.skip("set CK_STRANDS_BASE and CK_STRANDS_ADAPTER for released LoRA weights")
    assert base_path and adapter_path
    base_path, adapter_path = Path(base_path), Path(adapter_path)
    for path, digest in (
        (base_path / BASE_SHARD, BASE_SHA256),
        (adapter_path / "lora/adapter_model.safetensors", ADAPTER_SHA256),
    ):
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
    return base_path, adapter_path


@pytest.mark.parametrize("target", TARGETS)
def test_released_strands_projection(tmp_path, target, released_assets):
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    base_path, adapter_path = released_assets
    config = json.loads((adapter_path / "lora/adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == "Qwen/Qwen3.5-2B-Base"
    assert (config["r"], config["lora_alpha"], config["use_rslora"]) == (48, 96, False)
    index = json.loads((base_path / "model.safetensors.index.json").read_text())["weight_map"]
    base_key = "model.language_model." + target + ".weight"
    adapter_key = "base_model.model." + target
    assert index[base_key] == BASE_SHARD
    with safe_open(base_path / BASE_SHARD, framework="pt", device="cpu") as weights:
        weight = weights.get_tensor(base_key)
        assert weight.dtype == torch.bfloat16
        base = weight.float()
    with safe_open(adapter_path / "lora/adapter_model.safetensors", framework="pt", device="cpu") as adapter:
        left, right = (adapter.get_tensor(f"{adapter_key}.lora_{key}.weight") for key in ("A", "B"))
    assert left.dtype == right.dtype == torch.float32
    assert left.shape[0] == right.shape[1] == config["r"]
    check_projection(torch, tmp_path, base, left, right, config["lora_alpha"] / config["r"])
