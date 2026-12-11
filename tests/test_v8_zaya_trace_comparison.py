"""Exercise the ZAYA trace report's paired-route and legacy-capture checks."""

import numpy as np
import pytest

from tests.replay_zaya_decoder_reference import bf16_ulp_distance, compare_trace


def test_trace_keeps_expert_switch_separate_from_residual_difference():
    native = {
        "layer_0_output": np.array([[3, 4]], dtype=np.float32),
        "layer_0_expert_ids": np.array([[0]], dtype=np.int32),
        "layer_1_expert_ids": np.array([[2]], dtype=np.int32),
        "layer_1_output": np.array([[5, 6]], dtype=np.float32),
    }
    oracle = {
        "layer_0_output_step_0": np.array([[[3, 4.125]]], dtype=np.float32),
        "layer_1_expert_ids_step_0": np.array([[[7]]], dtype=np.int32),
        "layer_1_output_step_0": np.array([[[5, 6]]], dtype=np.float32),
    }
    report = compare_trace(native, oracle, 0)
    assert report["paired_tensors"] == 3
    assert report["exact_tensors"] == 1
    assert report["unpaired_tensors"] == ["layer_0_expert_ids"]
    assert report["first_layer_difference"] == {"tensor": "layer_0_output", "max_abs": 0.125}
    assert report["first_expert_switch"] == {
        "tensor": "layer_1_expert_ids", "row": 0, "slot": 0, "native_id": 2, "expected_id": 7,
    }

    oracle["layer_1_expert_ids_step_0"] = oracle["layer_1_expert_ids_step_0"].astype(np.float32)
    with pytest.raises(ValueError, match="layer_1_expert_ids"):
        compare_trace(native, oracle, 0)


def test_rope_table_retains_publisher_rounding_at_long_positions():
    torch = pytest.importorskip("torch")
    from tests.zaya_reference_inputs import rope_tables

    # At these positions, dividing by the frequency denominator instead of
    # multiplying its rounded reciprocal changes a published BF16 table bit.
    _, sine = rope_tables(torch, 241, 242, 64)
    cosine, _ = rope_tables(torch, 594, 595, 64)
    assert sine.view(torch.uint16)[0, 9].item() == 0xBBBA
    assert cosine.view(torch.uint16)[0, 4].item() == 0xBC5B



def test_logit_ulp_distance_reports_bf16_values_only():
    oracle = np.array([-69.5, 2, -0.0], dtype=np.float32)
    observed = np.array([-69, 2, 0.0], dtype=np.float32)
    assert bf16_ulp_distance(observed, oracle) == 1
    assert bf16_ulp_distance(oracle, oracle) == 0
    observed[0] = -69.1
    assert bf16_ulp_distance(observed, oracle) is None
