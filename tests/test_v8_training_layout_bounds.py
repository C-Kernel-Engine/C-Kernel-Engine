"""Exercise the offline audit and codegen on the same real backward layout."""

import pytest
from tests import test_v8_selective_training as tiny
import validate_train_memory_layout_v8 as audit


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "wrong_region",
        "truncated_region",
        "short_m",
        "short_v",
        "stale_end",
        "region_overlap",
        "miscount",
        "wrong_dtype",
    ],
)
def test_inconsistent_training_plan_is_rejected_before_c(fault):
    ir = tiny.lower(tiny.fixture())
    plan = tiny.planner.build_layout(ir, None, 64, True)
    tensors = {t["id"]: t for t in plan["tensors"]}
    regions = {r["name"]: r for r in plan["regions"]}
    assert audit._validate_layout(plan, ir, True)["passed"]
    if fault == "duplicate":
        tensors["act.bridge"]["id"] = "act.up"
        plan["tensors"].append(dict(tensors["act.bridge"], id="act.bridge"))
    elif fault == "wrong_region":
        tensors["act.up"]["region"] = "grads"
    elif fault == "truncated_region":
        regions["activations"]["bytes"] -= 4
    elif fault in ("short_m", "short_v"):
        slot = tensors[f"optimizer.{fault[-1]}.score"]
        slot["bytes"] -= 4
        slot["end"] -= 4
        slot["numel"] -= 1
    elif fault == "stale_end":
        tensors["act.up"]["end"] -= 4
    elif fault == "region_overlap":
        regions["optimizer_m"]["bytes"] += 4
    elif fault == "miscount":
        regions["activations"]["count"] -= 1
    else:
        tensors["optimizer.m.up"]["dtype"] = "bf16"
    result = audit._validate_layout(plan, ir, True)
    with pytest.raises(RuntimeError):
        tiny.codegen.generate_c(ir, tiny.REGISTRY, layout=plan)
    assert not result["passed"]


def test_byte_zero_is_a_real_offset():
    assert audit._collect_intervals([dict(id="w", offset=0, end=4)]) == [(0, 4, "w")]
