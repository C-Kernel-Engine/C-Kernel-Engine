"""Check the compiler-owned camera-to-GEN edge in a single call."""

import json

import numpy as np
import pytest

from version.v8.scripts.build_cosmos_action_velocity_v8 import build_circuit as build_velocity
from version.v8.scripts.build_cosmos_camera_observation_v8 import build_circuit as build_camera
from version.v8.scripts.build_cosmos_camera_policy_step_v8 import build_circuit
from version.v8.scripts.xray_operation_bundle_v8 import BundleError, verify_edge
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


@pytest.mark.filterwarnings("error:BRING-UP REDUCTION GAP")
def test_camera_conditions_the_native_joint_policy_step(tmp_path):
    geometry = dict(heads=4, kv_heads=2, dim=6, inner=19, prefix_rows=3, axis_pairs=(1, 1), action_width=7, banks=3)
    model_width = 18
    combined = build_circuit(
        2, 5, 3, height=16, width=16, model_width=model_width, base_channels=7, latent_channels=3, **geometry,
    )
    camera = build_camera(1, 16, 16, model_width=model_width, base_channels=7, latent_channels=3)
    joint = build_velocity(2, 5, width=model_width, vision=(1, 3, 12), **geometry)
    rng = np.random.default_rng(68)

    def bf16(values):
        bits = values.astype(np.float32).view(np.uint32)
        return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

    weights = {
        name: (bf16(rng.normal(0, 0.10, shape) + ("gamma" in name or name.endswith("norm.weight")))
               if dtype == "BF16" else np.linspace(1.0, 0.001, num=shape[0], dtype=np.float32))
        for name, (shape, dtype) in combined[2].items()
    }
    weights["camera.latents_inv_std"] = bf16(np.array([0.8, 1.1, 1.5]))

    def compile_graph(name, declaration):
        graph, config, schema = declaration
        folder = tmp_path / name
        folder.mkdir()
        run, arena, view, _ = compile_checked_weight_graph(
            folder, graph, {key: weights[key] for key in schema}, schema, source_config=config,
        )
        return lambda: run(arena, len(arena)), view

    run_combo, combo = compile_graph("combined", combined)
    run_camera, camera_view = compile_graph("camera", camera)
    run_joint, joint_view = compile_graph("joint", joint)

    for name in ("noisy_vision_patches", "vision_timestep", "actions", "timestep_embedding",
                 "layer_0.prefix_key", "layer_0.prefix_value", "layer_1.prefix_key", "layer_1.prefix_value"):
        value = bf16(rng.normal(0, 0.1, combo(name, np.uint16).shape))
        combo(name, np.uint16)[:] = joint_view(name, np.uint16)[:] = value
    for name, value in (
        ("domains", np.arange(5) % 3),
        ("positions", np.arange(27).reshape(9, 3)),
        ("ranges", [0, 12, 12, 12]),
    ):
        combo(name, np.int32)[:] = joint_view(name, np.int32)[:] = value

    previous, first = None, None
    for request, amplitude in enumerate((0.7, -0.7, 0.7)):
        pixels = bf16(amplitude * np.linspace(-1, 1, 3 * 16 * 16).reshape(3, 1, 16, 16))
        combo("camera.video", np.uint16)[:] = camera_view("video", np.uint16)[:] = pixels
        assert run_combo() == run_camera() == 0
        joint_view("clean_vision", np.uint16)[:] = camera_view("vision_prefix", np.uint16)
        verify_edge("camera-to-policy", joint_view("clean_vision", np.uint16), combo("camera.vision_prefix", np.uint16))
        assert run_joint() == 0
        if previous is not None:
            assert any(np.any(combo(name, np.uint16) != previous[name])
                       for name in ("vision_velocity", "velocity"))
        previous = {name: combo(name, np.uint16).copy() for name in ("vision_velocity", "velocity")}
        for name, actual in previous.items():
            np.testing.assert_array_equal(actual, joint_view(name, np.uint16))
        if request == 0:
            first = previous
        if request == 2:
            for name, expected in first.items():
                np.testing.assert_array_equal(previous[name], expected)
    # A shape-valid RGB channel permutation on the oracle side must break
    # agreement with the connected call. Restore it and require exact recovery.
    camera_view("video", np.uint16)[:] = pixels[::-1]
    assert run_camera() == 0
    joint_view("clean_vision", np.uint16)[:] = camera_view("vision_prefix", np.uint16)
    assert run_joint() == 0
    with pytest.raises(BundleError, match="camera-to-policy"):
        verify_edge("camera-to-policy", joint_view("clean_vision", np.uint16), combo("camera.vision_prefix", np.uint16))
    assert any(np.any(joint_view(name, np.uint16) != value) for name, value in previous.items())
    camera_view("video", np.uint16)[:] = pixels
    assert run_camera() == 0
    joint_view("clean_vision", np.uint16)[:] = camera_view("vision_prefix", np.uint16)
    assert run_joint() == 0
    for name, value in previous.items():
        np.testing.assert_array_equal(joint_view(name, np.uint16), value)
    combo("camera.video", np.uint16)[0, 0, 0, 0] = 0x7FC1
    assert run_combo() == -3
    for name, expected in previous.items():
        np.testing.assert_array_equal(combo(name, np.uint16), expected)


@pytest.mark.parametrize("position_dtype", ["i32", "fp32"])
@pytest.mark.filterwarnings("error:BRING-UP REDUCTION GAP")
def test_camera_and_text_drive_four_native_joint_updates(tmp_path, position_dtype):
    from version.v8.scripts.build_cosmos_camera_policy_step_v8 import build_policy_loop
    from version.v8.scripts.build_cosmos_native_timestep_v8 import (
        PUBLISHED_TIMESTEP_WEIGHTS, timestep_artifact,
    )

    geometry = dict(heads=4, kv_heads=2, dim=6, inner=19, axis_pairs=(1, 1), action_width=7, banks=3, frequencies=8)
    graph, config, schema, times = build_policy_loop(
        2, 5, 3, 4, 5.0, observation_rows=3, vocabulary=20,
        height=16, width=16, model_width=18, base_channels=7, latent_channels=3,
        position_dtype=position_dtype, raw_action_width=3, conditioned_action_rows=1, **geometry,
    )
    rng = np.random.default_rng(771)

    def bf16(values):
        bits = values.astype(np.float32).view(np.uint32)
        return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

    weights = {name: bf16(rng.normal(0, 0.15, shape) + ("gamma" in name or name.endswith("norm.weight")))
               for name, (shape, dtype) in schema.items() if dtype == "BF16"}
    weights["camera.latents_inv_std"] = bf16(np.array([0.8, 1.1, 1.5]))
    weights["inv_freq"] = np.linspace(1.0, 0.001, 3, dtype=np.float32)
    weights.update(timestep_artifact(times, 8, {
        name: rng.normal(0, 0.1, schema[name][0]).astype(np.float32) for name in PUBLISHED_TIMESTEP_WEIGHTS
    }))
    ends = ("step_3_next_latent", "vision.step_3_next_latent")
    velocities = [f"{stem}step_{step}_velocity" for stem in ("", "vision.") for step in (0, 3)]
    pixels = bf16(rng.normal(0, 0.2, (3, 1, 16, 16)))
    text_ids = [1, 3, 6]
    integers = {
        "domains": np.arange(5) % 3, "positions": np.arange(27).reshape(9, 3),
        "ranges": [0, 12, 12, 12], "und.positions": np.arange(9).reshape(3, 3),
        "und.ranges": [0, 3, 3, 3], "und.token_ids": text_ids,
    }
    position_type = np.float32 if position_dtype == "fp32" else np.int32
    positions = integers.pop("positions").astype(position_type)
    if position_type == np.float32:
        positions[:, 0] += np.float32(0.5)
    initial = {
        name: rng.normal(0, 0.15, graph["activation_buffers"][name]["shape"])
        for name in ("initial", "vision.initial")
    }
    state = np.array([[0.082, -0.29, 0.64]], dtype=np.float32)
    retained = [*ends, *velocities]
    baseline = {}
    for label, keep in (("normal", None), ("compact", retained)):
        folder = tmp_path / label
        folder.mkdir()
        run, arena, view, _ = compile_checked_weight_graph(
            folder, graph, weights, schema, source_config=config, preserve_activations=keep,
        )
        if keep is not None:
            layout = json.loads((folder / "layout.json").read_text())
            reuse = layout["memory"]["activation_reuse"]
            assert len(arena) < reuse["original_arena_bytes"]
            with pytest.raises(ValueError, match="ephemeral"):
                view(reuse["ephemeral"][0])
        for name, value in integers.items():
            view(name, np.int32)[:] = value
        view("positions", position_type)[:] = positions
        view("camera.video", np.uint16)[:] = pixels
        view("action_state")[:] = state
        for name, value in initial.items():
            view(name)[:] = value
        assert run(arena, len(arena)) == 0
        for name in retained:
            np.testing.assert_array_equal(view(name), baseline.setdefault(name, view(name).copy()))
    assert run(arena, len(arena)) == 0
    before = {name: view(name).copy() for name in ends}
    for stem in ("", "vision."):
        assert np.any(view(stem + "step_0_velocity") != view(stem + "step_3_velocity"))
    for name, value, original, dtype in (
        ("camera.video", bf16(rng.normal(0, 0.3, pixels.shape)), pixels, np.uint16),
        ("und.token_ids", [10, 4, 16], text_ids, np.int32),
    ):
        view(name, dtype)[:] = value
        assert run(arena, len(arena)) == 0
        for result in ends:
            assert np.any(view(result) != before[result])
        view(name, dtype)[:] = original
        assert run(arena, len(arena)) == 0
        for result in ends:
            np.testing.assert_array_equal(view(result), before[result])
    # Submit a different observation, then re-submit the original to the
    # same arena. Rebind the initial solver state and camera/text/state inputs.
    other = bf16(rng.normal(0, 0.3, pixels.shape))
    view("camera.video", np.uint16)[:] = other
    view("und.token_ids", np.int32)[:] = [10, 4, 16]
    view("action_state")[:] = -state
    for name, value in initial.items():
        view(name)[:] = -value
    assert run(arena, len(arena)) == 0
    for result in ends:
        assert np.any(view(result) != before[result])
    view("camera.video", np.uint16)[:] = pixels
    view("und.token_ids", np.int32)[:] = text_ids
    view("action_state")[:] = state
    for name, value in initial.items():
        view(name)[:] = value
    assert run(arena, len(arena)) == 0
    for result in ends:
        np.testing.assert_array_equal(view(result), before[result])
    if position_type == np.float32:
        view("positions", position_type)[:] = positions.astype(np.int32)
        assert run(arena, len(arena)) == 0
        for result in ends:
            assert np.any(view(result) != before[result])
        view("positions", position_type)[:] = positions
        assert run(arena, len(arena)) == 0
        for result in ends:
            np.testing.assert_array_equal(view(result), before[result])
    from version.v8.scripts.cosmos_droid_observation_v8 import bind_text_geometry

    # Compare a shorter request in the resident arena against an
    # independently lowered graph with exactly that prefix capacity.
    bind_text_geometry(view, "", text_ids, positions)
    assert run(arena, len(arena)) == 0
    full_request = {name: view(name).copy() for name in ends}
    short_positions = positions + 1
    bind_text_geometry(view, "", text_ids[:2], short_positions)
    view("camera.video", np.uint16)[:] = other
    view("action_state")[:] = -state
    assert run(arena, len(arena)) == 0
    short_request = {name: view(name).copy() for name in ends}
    for name in ends:
        assert np.any(short_request[name] != full_request[name])
    view("und.token_ids", np.int32)[2] = 19
    assert run(arena, len(arena)) == 0
    for name in ends:
        np.testing.assert_array_equal(view(name), short_request[name])

    exact_graph, exact_config, exact_schema, _ = build_policy_loop(
        2, 5, 3, 4, 5.0, observation_rows=2, vocabulary=20,
        height=16, width=16, model_width=18, base_channels=7, latent_channels=3,
        position_dtype=position_dtype, raw_action_width=3, conditioned_action_rows=1, **geometry,
    )
    assert exact_schema == schema
    exact_folder = tmp_path / "exact_prefix"
    exact_folder.mkdir()
    exact_run, exact_arena, exact, _ = compile_checked_weight_graph(
        exact_folder, exact_graph, weights, exact_schema, source_config=exact_config,
        preserve_activations=retained,
    )
    bind_text_geometry(exact, "", text_ids[:2], short_positions)
    exact("domains", np.int32)[:] = integers["domains"]
    exact("camera.video", np.uint16)[:] = other
    exact("action_state")[:] = -state
    for name, value in initial.items():
        exact(name)[:] = value
    assert exact_run(exact_arena, len(exact_arena)) == 0
    for name in ends:
        np.testing.assert_array_equal(short_request[name], exact(name))

    bind_text_geometry(view, "", text_ids, positions)
    view("camera.video", np.uint16)[:] = pixels
    view("action_state")[:] = state
    assert run(arena, len(arena)) == 0
    for name in ends:
        np.testing.assert_array_equal(view(name), full_request[name])
    before = full_request
    view("camera.video", np.uint16)[0, 0, 0, 0] = 0x7FC1
    assert run(arena, len(arena)) == -3
    for result in ends:
        np.testing.assert_array_equal(view(result), before[result])


def test_policy_buffer_authoring_is_hash_seed_independent():
    import os
    import subprocess
    import sys

    source = """
import json
from version.v8.scripts.build_cosmos_camera_policy_step_v8 import build_policy_loop
print(json.dumps(build_policy_loop(
    2, 5, 3, 4, 5.0, observation_rows=3, vocabulary=20, height=16, width=16,
    model_width=18, base_channels=7, latent_channels=3, heads=4, kv_heads=2,
    dim=6, inner=19, axis_pairs=(1, 1), action_width=7, banks=3, frequencies=8,
    unconditional_prefix_rows=2, native_unconditional=True, guidance_interval=(960, 1001),
)))
"""
    circuits = [
        subprocess.check_output([sys.executable, "-c", source], env=dict(os.environ, PYTHONHASHSEED=seed))
        for seed in ("1", "7", "19")
    ]
    assert circuits[0] == circuits[1] == circuits[2]


def test_released_policy_xray(tmp_path, record_property):
    """Replay the reduced recorded fixture with retained activations on an asset host."""
    import os
    import subprocess
    import sys

    frame = os.getenv("CK_COSMOS_XRAY_FRAME")
    if not frame:
        pytest.skip("set CK_COSMOS_XRAY_FRAME to enable the recorded attention diagnosis")
    output = tmp_path / "recorded"
    command = [sys.executable, "-m", "tests.replay_v8_cosmos_policy",
               "--checkpoint", os.environ["CK_COSMOS_XRAY_CHECKPOINT"],
               "--reference", os.environ["CK_COSMOS_REFERENCE"], "--frame", frame,
               "--output", str(output), "--warmups", "0", "--repeats", "1", "--xray"]
    process = subprocess.run(command, check=False)
    report = json.loads((output / "summary.json").read_text())
    result = report["attention_diagnosis"]
    record_property("attention_verdict", result["verdict"])
    record_property("model_parity", report["parity"])
    print(json.dumps({"attention": result, "model_parity": report["parity"]}), flush=True)
    assert result["verdict"] != "insufficient_capture", result
    assert process.returncode == 0 and report["parity"] == "PASS", report["parity"]



def test_droid_raw_observation_profile(tmp_path):
    pytest.importorskip("torch")
    tokenizers = pytest.importorskip("tokenizers")
    from version.v8.scripts.cosmos_droid_observation_v8 import CAMERAS, read_camera_files, read_observation

    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<unk>": 0, "Lift": 4000}, unk_token="<unk>"))
    tokenizer.add_special_tokens(["<unk>"])
    colors = (23, 91, 210)
    joints = np.arange(7, dtype=np.float32).reshape(1, 7) / 5
    fields = {"observation/" + name: np.full((36, 64, 3), color, np.uint8)
              for name, color in zip(CAMERAS, colors, strict=True)}
    fields.update({"prompt": "Lift", "observation/joint_position": joints,
                   "observation/gripper_position": np.float32(0.875)})
    source = tmp_path / "observation.npz"
    np.savez(source, **fields)
    result = read_observation(source, tokenizer)
    assert result.token_ids == (1, 4000, 11, 20)
    assert result.canvas.shape == (3, 544, 736)
    np.testing.assert_array_equal(result.state, np.concatenate((joints, [[0.125]]), axis=1))
    np.testing.assert_array_equal(result.canvas[:, 50, 10], colors[0])
    np.testing.assert_array_equal(result.canvas[:, 490, 140], colors[1])
    np.testing.assert_array_equal(result.canvas[:, 490, 540], colors[2])
    from PIL import Image

    paths = [tmp_path / (name + ".png") for name in CAMERAS]
    for path, name in zip(paths, CAMERAS, strict=True):
        Image.fromarray(fields["observation/" + name]).save(path)
    decoded = read_camera_files(paths, "Lift", joints.ravel().tolist(), 0.875, tokenizer)
    np.testing.assert_array_equal(decoded.canvas, result.canvas)
    np.testing.assert_array_equal(decoded.state, result.state)
    assert decoded.token_ids == result.token_ids
    fields["prompt"] = "missing"
    np.savez(source, **fields)
    with pytest.raises(ValueError, match="invalid token"):
        read_observation(source, tokenizer)
