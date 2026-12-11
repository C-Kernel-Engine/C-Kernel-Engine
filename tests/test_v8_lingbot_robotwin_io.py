"""Verify recorded RoboTwin processor artifacts independently of the action expert."""

import os
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file

from version.v8.scripts.lingbot_robotwin_io_v8 import RoboTwinIO, _slot_indices


def test_slot_mapping_rejects_overlap_and_incomplete_coordinates():
    joints = {"first": 20, "second": 35}
    with pytest.raises(ValueError, match="overlapping"):
        _slot_indices(joints, {"first": [[0, 8]], "second": [[7, 14]]}, 14, 55)
    with pytest.raises(ValueError, match="unbound"):
        _slot_indices(joints, {"first": [[0, 6]], "second": [[7, 14]]}, 14, 55)


def test_released_robotwin_processor_units():
    directory = os.environ.get("CK_LINGBOT_ROBOTWIN_PROCESSOR")
    if not directory:
        pytest.skip("pinned RoboTwin processor sidecars are required")
    torch = pytest.importorskip("torch")
    directory = Path(directory)
    stats = {}
    for role, filename in [
        ("state", "policy_preprocessor_step_3_normalizer_processor.safetensors"),
        ("action", "policy_postprocessor_step_1_unnormalizer_processor.safetensors"),
    ]:
        stats[role] = load_file(directory / filename)
    state_low = torch.from_numpy(stats["state"]["observation.state.q01"])
    state_high = torch.from_numpy(stats["state"]["observation.state.q99"])
    action_low = torch.from_numpy(stats["action"]["action.q01"])
    action_high = torch.from_numpy(stats["action"]["action.q99"])
    state_width = state_high - state_low
    state_width = torch.where(state_width == 0, 1e-8, state_width)
    action_width = action_high - action_low
    action_width = torch.where(action_width == 0, 1e-8, action_width)

    contract = RoboTwinIO.load(directory)
    raw = torch.stack((state_low, state_high, 1.25 * state_high - 0.25 * state_low))
    normalized = 2 * (raw - state_low) / state_width - 1
    expected = torch.zeros((3, 55), dtype=torch.float32)
    expected[:, :12] = normalized[:, [*range(6), *range(7, 13)]]
    expected[:, 28:30] = normalized[:, [6, 13]]
    np.testing.assert_array_equal(contract.encode_state(raw.numpy()), expected.numpy())

    actions = torch.linspace(-1.25, 1.25, 50 * 55).reshape(50, 55)
    raw_slots = actions[:, [*range(6), 28, *range(6, 12), 29]]
    expected = (raw_slots + 1) * action_width / 2 + action_low
    np.testing.assert_array_equal(contract.decode_actions(actions.numpy()), expected.numpy())
    with pytest.raises(ValueError, match="finite rows"):
        contract.decode_actions(np.full((50, 55), np.nan, dtype=np.float32))
