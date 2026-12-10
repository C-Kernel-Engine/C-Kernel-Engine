"""Check the generated REKI state-to-trajectory path on supplied VLM rows."""

import hashlib
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pytest

from tests.test_v8_reki_action_stack import torch_stack
from tests.test_v8_reki_adaptive_norm import bits, released_checkpoint
from version.v8.scripts.build_reki_action_stack_v8 import fill_ranges
from version.v8.scripts.build_reki_conditioned_schedule_v8 import (
    EXPERT, STATE_PROJECTION, build_circuit, modulation_weights, schedule_constants,
)
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.reki_projection_layout_v8 import PACKED, pack_weight


def checkpoint_weights(torch, checkpoint, schema):
    from safetensors import safe_open

    with safe_open(checkpoint, framework="pt", device="cpu") as source:
        weights = {}
        for name in schema:
            if name.startswith("conditioning.") or name == "action_mask":
                continue
            key = name if name.startswith("model.") else (
                "model." + name if name.startswith("action_") else EXPERT + "." + name
            )
            weights[name] = source.get_tensor(key)
        return weights, source.get_tensor(EXPERT + ".registers")


@pytest.mark.parametrize("case", ["synthetic", "captured", "recorded", "connected"])
def test_generated_reki_conditioning(tmp_path, case, request):
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F

    released = case != "synthetic"
    capture = None
    recorded_inputs = {}
    generated_features = None
    backbone_timing = {}
    if case == "connected":
        vision_bundle = os.getenv("CK_REKI_VISION_BUNDLE")
        decoder_bundle = os.getenv("CK_REKI_POSITIONED_BUNDLE")
        if not vision_bundle or not decoder_bundle:
            pytest.skip("set CK_REKI_VISION_BUNDLE and CK_REKI_POSITIONED_BUNDLE to generated runtimes")
    if released:
        checkpoint, _ = request.getfixturevalue("released_checkpoint")
        environment, digest = {
            "captured": ("CK_REKI_VLM_CAPTURE", "07a7864051ed21f73b637238b0ba2e9a8afc201b76a48e3ce377e285c8aa8d07"),
            "recorded": ("CK_REKI_LIBERO_RECORDING", "43754e3947b043cb91ac11047d9174d7d5a6c9277d9ed5866b9e44ed1259d2a7"),
        }["recorded" if case == "connected" else case]
        capture_path = os.environ.get(environment)
        if not capture_path:
            pytest.skip(f"set {environment} to the pinned CPU VLM feature packet")
        with Path(capture_path).open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == digest
        with np.load(capture_path, allow_pickle=False) as packet:
            capture = torch.from_numpy(packet["hidden"][0]).view(torch.bfloat16)
            if case in {"recorded", "connected"}:
                recorded_inputs = {f"{tag}_{key}": torch.from_numpy(packet[f"{tag}_{key}"])
                                   for tag in ("self", "cross", "source") for key in ("cos", "sin")}
                recorded_inputs["conditioning.state"] = torch.from_numpy(packet["state"][None])
            if case == "connected":
                from tests.reki_native_backbone import recorded_backbone

                rows, backbone_timing = recorded_backbone(packet, Path(vision_bundle), Path(decoder_bundle))
                generated_features = torch.from_numpy(rows).bfloat16()
        steps, actions, registers, width, layers = 10, 10, 32, 768, 10
        source_rows, source_width, heads, inner, rotary = *capture.shape, 12, 3072, 64
        act_width, valid_width = 32, 7
    else:
        steps, actions, registers, width, layers = 4, 3, 2, 16, 2
        source_rows, source_width, heads, inner, rotary = 5, 13, 2, 23, 4
        act_width, valid_width = 5, 3

    graph, config, schema = build_circuit(
        steps, actions, register_rows=registers, prior_rows=0, source_rows=source_rows,
        action_width=act_width, valid_action_width=valid_width, width=width, source_width=source_width,
        heads=heads, inner=inner, rotary_dim=rotary, layers=layers, packed_projections=released, panel_conditioning=released,
    )
    rng = torch.Generator().manual_seed(795)
    if released:
        weights, register_weights = checkpoint_weights(torch, checkpoint, schema)
    else:
        weights = {
            name: (torch.randn(shape, generator=rng) * 0.09).to(torch.bfloat16 if dtype == "BF16" else torch.float32)
            for name, (shape, dtype) in schema.items()
        }
        register_weights = (torch.randn(registers, width, generator=rng) * 0.2).bfloat16()
    weights.update({name: torch.from_numpy(value) for name, value in schedule_constants(steps, width, act_width).items()})
    weights["action_mask"] = (torch.arange(act_width) < valid_width).float()

    operations = graph["block_types"]["block"]["body"]["ops"]
    external = {
        ref.removeprefix("external:")
        for op in operations for ref in op["graph_slots"]["inputs"].values() if ref.startswith("external:")
    }
    assert "dt" not in external
    assert not any(name.endswith("modulation") for name in external)
    packed = {op["weight_refs"]["weight"] for op in operations if op["kernel"] == PACKED}
    artifact = {}
    for name, tensor in weights.items():
        array = bits(tensor, torch) if schema[name][1] == "BF16" else tensor.numpy()
        artifact[name] = pack_weight(array) if name in packed else array

    modulation = modulation_weights(layers)
    checkpoints = [f"step_{index}.next_latent" for index in range(steps)]
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, artifact, schema, source_config=config, target_isa="avx2_fma" if released else "portable",
    )
    inputs = {}
    for name in sorted(external):
        if name.endswith("_ranges"):
            continue
        shape = graph["activation_buffers"][name]["shape"]
        value = torch.randn(shape, generator=rng) * 0.2
        if name == "vlm" and capture is not None:
            value = capture
        if name == "registers":
            value = register_weights
        if name in recorded_inputs:
            value = recorded_inputs[name]
            assert list(value.shape) == shape
        if config["activation_buffer_dtypes"][name] == "bf16":
            value = value.bfloat16()
            view(name, np.uint16)[:] = bits(value, torch)
        else:
            view(name)[:] = value.numpy()
        inputs[name] = value

    if generated_features is not None:
        # Only native execution uses generated rows. The independent oracle
        # still consumes its own publisher VLM output from this same observation.
        view("vlm", np.uint16)[:] = bits(generated_features, torch)

    for tag in ("self", "cross", "source"):
        name = tag + "_cos"
        if name in recorded_inputs:
            continue
        angles = torch.randn(inputs[name].shape, generator=rng)
        for key, value in (("cos", angles.cos()), ("sin", angles.sin())):
            name = f"{tag}_{key}"
            inputs[name] = value.bfloat16()
            view(name, np.uint16)[:] = bits(inputs[name], torch)

    dt = -1.0 / steps
    for prefix, count, register_rows, prior in (("", actions + registers, registers, 0),
                                                 ("continuation_", actions, 0, registers)):
        own, cross = fill_ranges(count, register_rows, prior, source_rows)
        view(prefix + "self_ranges", np.int32)[:] = own
        view(prefix + "cross_ranges", np.int32)[:] = cross

    def dense(prefix, value):
        return F.linear(value, weights[prefix + ".weight"], weights[prefix + ".bias"])

    def oracle(state):
        # Publisher computes the sinusoid phase in FP64 and the two time dense layers in FP32.
        periods = 0.004 * (4.0 / 0.004) ** torch.linspace(0, 1, width // 2, dtype=torch.float64)
        times = (1.0 + torch.arange(steps, dtype=torch.float64) * dt).float()
        phase = (1.0 / periods * 2 * torch.pi)[None, :] * times[:, None]
        features = torch.cat((phase.sin(), phase.cos()), dim=-1).float()
        time = F.silu(dense("model.time_mlp_out", F.silu(dense("model.time_mlp_in", features))))
        proprio = F.gelu(dense(STATE_PROJECTION, state)).float()
        condition = (time + dense("model.state_adaln_proj", proprio)).bfloat16()
        values = {name: dense(key, condition).reshape(steps, 3, width) for name, key in modulation.items()}

        x = inputs["latent"]
        trajectory = []
        cross_cache = {}
        tables = {name: inputs[name] for name in ("self_cos", "self_sin", "cross_cos", "cross_sin",
                                                 "source_cos", "source_sin")}
        for step in range(steps):
            registers_this_step = registers if not step else 0
            current = dict(tables)
            current.update({name: value[step] for name, value in values.items()})
            x = x * weights["action_mask"]
            hidden = dense("action_in_proj", x).bfloat16()
            if not step:
                hidden = torch.cat((register_weights, hidden))
            features = torch_stack(torch, hidden, inputs["vlm"], current, weights,
                                   rows=len(hidden), registers=registers_this_step, prior=0 if not step else registers,
                                   heads=heads, dim=width // heads, rotary=rotary, layers=layers,
                                   cross_cache=cross_cache)
            if not step:
                for item in ("cos", "sin"):
                    for kind in ("self", "cross"):
                        tables[f"{kind}_{item}"] = inputs[f"{kind}_{item}"][registers:]
                    tables[f"prior_{item}"] = inputs[f"self_{item}"][:registers]
                for layer in range(layers):
                    tag = f"layers.{layer}.self_attn."
                    tables[tag + "prior_k"] = features[tag + "k_norm"][:registers]
                    tables[tag + "prior_v"] = features[tag + "v_proj"][:registers]
            y = features[f"layers.{layers - 1}.ff.output"][registers_this_step:].float()
            scale, shift, _ = current["final_modulation"].float().unbind()
            rms = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)
            normalized = (rms * (1 + scale) + shift).bfloat16()
            x = x + dt * dense("action_out_proj", normalized.float())
            trajectory.append(x)
        return values, trajectory

    original_state = inputs["conditioning.state"]
    assert run(arena, len(arena)) == 0
    oracle(original_state)
    native_times, oracle_times = [], []
    for _ in range(3):
        start = perf_counter()
        assert run(arena, len(arena)) == 0
        native_times.append(perf_counter() - start)
        start = perf_counter()
        modulation_rows, trajectory = oracle(original_state)
        oracle_times.append(perf_counter() - start)

    for name, expected in modulation_rows.items():
        actual = np.stack([view(f"step_{index}.{name}", np.uint16).copy() for index in range(steps)])
        actual = (actual.astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_allclose(actual, expected.float().numpy(), atol=0.009, rtol=0.025, err_msg=name)

    def check_actions(expected):
        return [
            float(np.abs(view(name)[:, :valid_width] - value.numpy()[:, :valid_width]).max())
            for name, value in zip(checkpoints, expected, strict=True)
        ]

    errors = check_actions(trajectory)
    print({"case": case, "max_abs_per_step": errors, "native_median_seconds": median(native_times),
           "cached_oracle_median_seconds": median(oracle_times), **backbone_timing})
    tolerance = 0.01 if released else 2e-5
    assert max(errors) <= tolerance
    if case == "connected":
        from tests.reki_native_backbone import replay_in_native_process

        standalone = replay_in_native_process(
            capture_path, Path(vision_bundle), Path(decoder_bundle), tmp_path, arena, checkpoints,
        )
        np.testing.assert_array_equal(standalone, np.stack([view(name) for name in checkpoints]))
    baseline = view(checkpoints[-1]).copy()
    view("conditioning.state", np.uint16)[:] = bits(-original_state, torch)
    assert run(arena, len(arena)) == 0
    assert np.any(view(checkpoints[-1])[:, :valid_width] != baseline[:, :valid_width])
    _, changed = oracle(-original_state)
    assert max(check_actions(changed)) <= tolerance
    changed_output = view(checkpoints[-1]).copy()
    view("conditioning.state", np.uint16)[0, 0] = 0x7FC0
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view(checkpoints[-1]), changed_output)
    view("conditioning.state", np.uint16)[:] = bits(original_state, torch)
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view(checkpoints[-1]), baseline)
