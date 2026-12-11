"""Check the generated Wan mean-to-Cosmos vision projection boundary."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_cosmos_camera_observation_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def case(folder, torch, weights, graph, config, schema, frames, side, *, patch=2):
    from torch.nn import functional as F

    def bits(x):
        return x.contiguous().view(torch.uint16).numpy()

    run, arena, view, _ = compile_checked_weight_graph(
        folder, graph, {name: bits(tensor) for name, tensor in weights.items()}, schema, source_config=config,
    )
    rng = torch.Generator().manual_seed(802)
    pixels = (torch.rand(3, frames, side, side, generator=rng) * 2 - 1).bfloat16()
    view("video", np.uint16)[:] = bits(pixels)
    assert run(arena, len(arena)) == 0
    output = view("vision_prefix", np.uint16)
    first = output.copy()
    moments = torch.from_numpy(view("camera_moments", np.uint16).copy()).view(torch.bfloat16)
    mean, inv_std = (weights[f"camera.latents_{suffix}"][:, None, None, None] for suffix in ("mean", "inv_std"))
    clean = (moments[: moments.size(0) // 2, :1] - mean) * inv_std
    c, t, h, w = clean.shape
    clean = F.pad(clean, (0, -w % patch, 0, -h % patch))
    h, w = clean.shape[-2:]
    packed = clean.reshape(c, t, h // patch, patch, w // patch, patch).permute(1, 2, 4, 3, 5, 0)
    packed = packed.reshape(-1, patch * patch * c)
    np.testing.assert_array_equal(view("camera_patches", np.uint16), bits(packed))
    projection, bias = weights["proj_in.weight"], weights["proj_in.bias"]
    expected = F.linear(packed.double(), projection.double(), bias.double()).float().bfloat16()
    np.testing.assert_array_equal(output, bits(expected))
    native = torch.from_numpy(first).view(torch.bfloat16)
    default = F.linear(packed, projection, bias)
    torch.testing.assert_close(native, default, atol=0.005, rtol=0.012)

    if frames > 1:
        view("video", np.uint16)[:, 1:] = bits(torch.full_like(pixels[:, 1:], 0.8125))
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(output, first)
    view("video", np.uint16)[0, 0, 0, 0] = 0x7FC1
    assert run(arena, len(arena)) == -3
    np.testing.assert_array_equal(output, first)
    view("video", np.uint16)[:] = bits(pixels)
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output, first)
    return dict(shape=list(native.shape), max_abs_vs_pytorch=float((native.float() - default.float()).abs().max()))


def test_generated_cosmos_camera_observation(tmp_path):
    torch = pytest.importorskip("torch")
    frames, side = 5, 16
    graph, config, schema = build_circuit(frames, side, side, base_channels=7, latent_channels=3, model_width=11)
    rng = torch.Generator().manual_seed(431)
    weights = {name: (torch.randn(shape, generator=rng) * 0.07 + ("gamma" in name)).bfloat16()
               for name, (shape, _) in schema.items()}
    weights["camera.latents_inv_std"] = torch.tensor([0.66, 1.25, 1.5]).bfloat16()
    case(tmp_path, torch, weights, graph, config, schema, frames, side)


def test_released_cosmos_camera_observation(tmp_path):
    release = os.environ.get("CK_COSMOS_DROID_RELEASE")
    if not release:
        pytest.skip("pinned Cosmos DROID VAE and transformer shards are required")
    torch = pytest.importorskip("torch")
    graph, config, schema = build_circuit(1, 32, 32)
    weights = released_camera_weights(Path(release), torch, schema)
    print(case(tmp_path, torch, weights, graph, config, schema, 1, 32), flush=True)


def released_camera_weights(root, torch, schema):
    from safetensors import safe_open
    vae = root / "vae" / "diffusion_pytorch_model.safetensors"
    with vae.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == (
            "230496cb59ff85bc9c040487737c4062480cb61c71e697b197b4c30142f2a0da")
    with safe_open(vae, framework="pt", device="cpu") as file:
        weights = {name: file.get_tensor(name) for name in schema if name.startswith(("encoder.", "quant_conv."))}
    vae_config_bytes = (root / "vae" / "config.json").read_bytes()
    assert hashlib.sha256(vae_config_bytes).hexdigest() == "2af4752d63e8b308b8bfd29798ec6663886583ab228d7c643f559612c54df1ca"
    vae_config = json.loads(vae_config_bytes)
    weights["camera.latents_mean"] = torch.tensor(vae_config["latents_mean"], dtype=torch.bfloat16)
    weights["camera.latents_inv_std"] = 1 / torch.tensor(vae_config["latents_std"], dtype=torch.bfloat16)
    directory = root / "transformer"
    shards = json.loads((directory / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    for name, digest in {
        "proj_in.weight": "7137a01f3a1ff7dc045d4d1b295bace8d6aacf331011df517eb9650039f24805",
        "proj_in.bias": "93d2d61a3ef88ed2c337da1660c8c15deb9cf6abd8631c5667e07722032ec445",
    }.items():
        with safe_open(directory / shards[name], framework="pt", device="cpu") as file:
            weights[name] = file.get_tensor(name)
            assert hashlib.sha256(weights[name].contiguous().view(torch.uint16).numpy()).hexdigest() == digest
    return weights


@pytest.mark.parametrize(("fixture_env", "frame_digest"), [
    ("CK_COSMOS_DROID_CANVAS", "928a21ed92a0b01d98ca93d668b609ff296443ba6b6d57a76f1af3f0c8aecf7e"),
    ("CK_COSMOS_DROID_THREE_VIEW", "b0a06df0dfd07525114e80cbbb3dc2e7b2dc4b459ef22ef3194f3cab46c787ea"),
])
def test_released_cosmos_camera_canvas(tmp_path, fixture_env, frame_digest):
    """Compare the recorded 544×736 canvas through the released VAE on CPU."""
    from time import perf_counter

    release = os.environ.get("CK_COSMOS_DROID_RELEASE")
    frame = os.environ.get(fixture_env)
    if not release or not frame:
        pytest.skip("set the released Cosmos checkout and pinned 544×736 camera canvas")
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
    from torch.nn import functional as F

    frame = Path(frame)
    assert hashlib.sha256(frame.read_bytes()).hexdigest() == frame_digest
    camera = np.load(frame, allow_pickle=False)
    assert camera.dtype == np.uint8 and camera.shape == (3, 544, 736)
    pixels = (torch.from_numpy(camera)[:, None].float() / 127.5 - 1).bfloat16()
    graph, config, schema = build_circuit(1, 544, 736)
    root = Path(release)
    weights = released_camera_weights(root, torch, schema)
    payload = {name: tensor.contiguous().view(torch.uint16).numpy() for name, tensor in weights.items()}
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, payload, schema, source_config=config,
        preserve_activations=["camera_moments", "camera_patches", "vision_prefix"],
    )
    view("video", np.uint16)[:] = pixels.view(torch.uint16).numpy()
    start = perf_counter()
    assert run(arena, len(arena)) == 0
    native_time = perf_counter() - start

    def unpack(name, leading=None):
        stored = view(name, np.uint16)
        if leading is not None:
            stored = stored[:leading]
        return torch.from_numpy(stored.copy()).view(torch.bfloat16)

    mean = weights["camera.latents_mean"][:, None, None, None]
    inv_std = weights["camera.latents_inv_std"][:, None, None, None]
    projection, bias = weights["proj_in.weight"], weights["proj_in.bias"]

    def pack(moments):
        normalized = (moments - mean) * inv_std
        c, t, h, w = normalized.shape
        return normalized.reshape(c, t, h // 2, 2, w // 2, 2).permute(1, 2, 4, 3, 5, 0).reshape(-1, 4 * c)

    encoder = AutoencoderKLWan.from_pretrained(root / "vae", torch_dtype=torch.bfloat16).eval()
    with torch.inference_mode():
        start = perf_counter()
        reference = encoder.encode(pixels[None]).latent_dist.mode()[0]
        projected = F.linear(pack(reference), projection, bias)
        oracle_time = perf_counter() - start
    native_mean = unpack("camera_moments", mean.numel())
    native_patches = unpack("camera_patches")
    native_prefix = unpack("vision_prefix")
    assert native_prefix.shape == (391, 2048)
    # Feed both suffix operations the native producer's exact operands.
    # This distinguishes VAE moment drift from packing and projection.
    np.testing.assert_array_equal(
        native_patches.view(torch.uint16).numpy(), pack(native_mean).view(torch.uint16).numpy(),
    )
    exact_projection = F.linear(native_patches.double(), projection.double(), bias.double()).float().bfloat16()
    np.testing.assert_array_equal(native_prefix.view(torch.uint16).numpy(), exact_projection.view(torch.uint16).numpy())
    same_input = F.linear(native_patches, projection, bias)
    print({
        "native_seconds": native_time, "pytorch_seconds": oracle_time, "arena_bytes": len(arena),
        "mean_max_abs": (native_mean.float() - reference.float()).abs().max().item(),
        "prefix_max_abs": (native_prefix.float() - projected.float()).abs().max().item(),
        "same_input_projection_max_abs": (native_prefix.float() - same_input.float()).abs().max().item(),
    }, flush=True)
    torch.testing.assert_close(native_mean, reference, atol=0.02, rtol=0.02)
    torch.testing.assert_close(native_prefix, projected, atol=0.03, rtol=0.025)


def test_released_three_camera_stem_arithmetic(tmp_path):
    """Locate the first camera kernel difference on the same recorded operands."""
    release = os.environ.get("CK_COSMOS_DROID_RELEASE")
    frame = os.environ.get("CK_COSMOS_DROID_THREE_VIEW")
    if not release or not frame:
        pytest.skip("pinned three-view canvas and DROID VAE are required")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open
    from torch.nn import functional as F

    from version.v8.scripts.build_wan_video_ingress_v8 import build_circuit as stem_circuit

    frame = Path(frame)
    assert hashlib.sha256(frame.read_bytes()).hexdigest() == (
        "b0a06df0dfd07525114e80cbbb3dc2e7b2dc4b459ef22ef3194f3cab46c787ea")
    vae = Path(release) / "vae" / "diffusion_pytorch_model.safetensors"
    with vae.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == (
            "230496cb59ff85bc9c040487737c4062480cb61c71e697b197b4c30142f2a0da")
    graph, config, schema = stem_circuit(1, 544, 736)
    with safe_open(vae, framework="pt", device="cpu") as source:
        weights = {name: source.get_tensor(name) for name in schema}

    def bits(data):
        return data.contiguous().view(torch.uint16).numpy()

    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, {k: bits(v) for k, v in weights.items()},
                                                     schema, source_config=config)
    image = torch.from_numpy(np.load(frame, allow_pickle=False))
    video = (image[:, None].float() / 127.5 - 1).bfloat16()
    view("video", np.uint16)[:] = bits(video)
    assert run(arena, len(arena)) == 0
    packed = video.reshape(3, 1, 272, 2, 368, 2).permute(0, 5, 3, 1, 2, 4).reshape(12, 1, 272, 368)
    np.testing.assert_array_equal(view("packed", np.uint16), bits(packed))
    inputs = F.pad(packed[None], (1, 1, 1, 1, 2, 0))
    weight, bias = (weights["encoder.conv_in." + name] for name in ("weight", "bias"))
    expected = F.conv3d(inputs.double(), weight.double(), bias.double())[0].float().bfloat16()
    output = view("output", np.uint16)
    np.testing.assert_array_equal(output, bits(expected))
    publisher = F.conv3d(inputs, weight, bias)[0]
    actual = torch.from_numpy(output.copy()).view(torch.bfloat16)
    torch.testing.assert_close(actual, publisher, atol=0.001, rtol=0.008)
    diff = (publisher.float() - actual.float()).abs()
    print({"same_operand_camera_stem": {
        "elements": diff.numel(), "different": int(torch.count_nonzero(diff)), "max_abs": diff.max().item(),
        "mkldnn": torch.backends.mkldnn.enabled, "torch_version": torch.__version__,
    }}, flush=True)
