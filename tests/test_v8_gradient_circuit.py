"""Mutation tests for strict derivative coverage, activation reads and storage."""
from copy import deepcopy

import pytest

from tests import test_v8_selective_training as base
from version.v8.scripts import build_training_capability_ledger_v8 as ledger


def lower(ir, rules):
    return base.backward.synthesize_ir2_backward(
        ir, base.REGISTRY, base.BINDINGS, rules, strict=True, allow_partial=False,
        checkpoint_policy="none",
    )


def test_new_training_map_requires_contract():
    providers = ledger.inventory()["providers"]
    providers.append(dict(id="unpaired", declared_training_forward=True))
    with pytest.raises(ValueError, match="unpaired"):
        ledger.validate_forward_contracts(providers, base.RULES)
    ir = base.fixture()
    ir["ops"][3]["kernel_id"] = "unpaired"
    registry = dict(kernels=[*base.REGISTRY["kernels"], dict(id="unpaired", modes={"training": True})])
    with pytest.raises(RuntimeError, match="invalid_provider_gradient_contract"):
        base.backward.synthesize_ir2_backward(
            ir, registry, base.BINDINGS, base.RULES, strict=True, allow_partial=False,
            checkpoint_policy="none",
        )


def test_disconnected_operation():
    ir = base.fixture()
    branch = deepcopy(ir["ops"][1])
    branch["op_id"] = 4
    branch["dataflow"]["outputs"]["y"]["tensor"] = "act.orphan"
    ir["tensors"]["act.orphan"] = deepcopy(ir["tensors"]["act.up"])
    ir["ops"].append(branch)
    with pytest.raises(RuntimeError, match="disconnected backward path for op_id=4"):
        base.lower(ir)


def test_shared_weight_missing_one_contribution():
    ir = base.fixture()
    rules = deepcopy(base.RULES)
    ir["ops"][3]["weights"]["W"] = ir["ops"][1]["weights"]["W"]
    ir["ops"][3]["save_for_backward"]["W"] = ir["ops"][1]["weights"]["W"]
    broken = deepcopy(rules["rules"]["matmul_backward"])
    broken["backward_ops"][0]["writes"] = broken["backward_ops"][0]["writes"][:1]
    rules["rules"]["broken"] = broken
    ir["ops"][3]["grad_rule"] = "broken"
    with pytest.raises(RuntimeError, match="missing weight gradient for op_id=3.*weight.up"):
        lower(ir, rules)


def test_missing_reverse_edge():
    ir = base.fixture()
    rules = deepcopy(base.RULES)
    rules["rules"]["matmul_backward"]["backward_ops"][0]["writes"].pop(0)
    with pytest.raises(RuntimeError, match="missing input gradient.*act.bridge"):
        lower(ir, rules)


def test_empty_rule_and_wrong_provider():
    ir = base.fixture()
    rules = deepcopy(base.RULES)
    rules["rules"]["matmul_backward"]["backward_ops"] = []
    with pytest.raises(RuntimeError, match="empty_backward_ops"):
        lower(ir, rules)
    for kid in ("moe_swiglu_expert_forward_f32", "hyper_connection_mix_f32"):
        ir["ops"][3]["kernel_id"] = kid
        with pytest.raises(RuntimeError, match="invalid_provider_gradient_contract"):
            base.lower(ir)


def test_saved_activation_schedule():
    ir = base.lower(base.fixture())
    layout = base.planner.build_layout(ir, None, 64, strict=True)
    tape = layout["activation_lifetimes"]
    rows = {row["tensor"]: row for row in tape["tensors"]}
    assert tape["retained_bytes"] == sum(r["bytes"] for r in rows.values())
    assert rows["act.up"]["producer"] == 1
    assert rows["act.up"]["last_read"] > rows["act.bridge"]["last_read"]
    assert rows["act.up"]["consumers"][0]["kernel"] == "gemm_backward_f32"
    ir["forward"].pop(1)
    with pytest.raises(ValueError, match="uninitialized saved activation.*act.up"):
        base.planner.build_layout(ir, None, 64, strict=True)


def test_codegen_rejects_corrupt_plan():
    ir = base.lower(base.fixture())
    plan = base.planner.build_layout(ir, None, 64, strict=True)
    for fault in ("overlap", "capacity", "bounds", "duplicate", "region"):
        layout = deepcopy(plan)
        rows = {r["id"]: r for r in layout["tensors"]}
        a, b = rows["act.up"], rows["act.bridge"]
        if fault == "overlap":
            a.update(offset=b["offset"], end=b["end"])
        elif fault == "capacity":
            rows["optimizer.m.up"]["bytes"] -= 4
            rows["optimizer.m.up"]["end"] -= 4
        elif fault == "bounds":
            layout["total_bytes"] -= 64
        elif fault == "duplicate":
            layout["tensors"].append(dict(a))
        else:
            a["region"] = "params"
        with pytest.raises(RuntimeError, match="layout|optimizer capacity"):
            base.codegen.generate_c(ir, base.REGISTRY, manifest={"config": ir["config"]}, layout=layout)


def test_checkpoint_requires_recompute_before_backward_read(tmp_path):
    from tests.test_v8_clef_joint_training import tiny

    graph, manifest = tiny("qwen3", tmp_path)
    ir = base.backward.synthesize_ir2_backward(
        graph, base.REGISTRY, base.BINDINGS, base.RULES, strict=True,
        allow_partial=False, checkpoint_policy="recompute_attn",
    )
    layout = base.planner.build_layout(ir, manifest, 64, strict=True)
    tape = layout["activation_lifetimes"]
    assert len(tape["recomputed"]) == 2
    assert not set(tape["recomputed"]).intersection(t["tensor"] for t in tape["tensors"])
    base.codegen.generate_c(ir, base.REGISTRY, manifest=manifest, layout=layout)
    ops = ir["backward"]
    i = next(i for i, op in enumerate(ops) if op.get("role") == "checkpoint_rematerialize")
    ops.append(ops.pop(i))
    with pytest.raises(RuntimeError, match="checkpoint read before recompute"):
        base.planner.build_layout(ir, manifest, 64, strict=True)


def test_codegen_cannot_skip_derivative():
    ir = base.lower(base.fixture())
    plan = base.planner.build_layout(ir, None, 64, strict=True)
    ir["backward"][1]["kernel_id"] = "unknown_derivative"
    with pytest.raises(ValueError, match="no callable declaration"):
        base.codegen.generate_c(ir, base.REGISTRY, manifest={"config": ir["config"]}, layout=plan)


def residual_training_graph():
    from tests.test_v8_circuit_training_lowering import lower_circuit_training, residual_fixture

    graph, weights, args = residual_fixture()
    return lower(lower_circuit_training(graph, weights, **args), base.RULES)


def test_reverse_stitch_rejects_misrouting_and_late_fanout():
    ir = residual_training_graph()
    registry = {row["id"]: row for row in base.REGISTRY["kernels"]}

    def check(graph):
        return base.backward.validate_circuit_stitch(
            graph["forward"], graph["backward"], graph["tensors"], registry)

    assert "grad.act.act.up" in check(ir)
    for field, wrong in (("d_output", "grad.act.act.bridge"), ("input", "act.bridge")):
        graph = deepcopy(ir)
        upstream = next(op for op in graph["backward"] if op["op"] == "up_backward_core")
        upstream["dataflow"]["inputs"][field]["tensor"] = wrong
        with pytest.raises(ValueError, match="misrouted"):
            check(graph)
    graph = deepcopy(ir)
    ops = graph["backward"]
    writes = [op for op in ops if op["op"] == "grad_accumulate"
              and op["dataflow"]["outputs"]["dst"]["tensor"] == "grad.act.act.up"]
    assert len(writes) == 2
    for defect in ("late", "duplicate"):
        candidate = deepcopy(ir)
        steps = candidate["backward"]
        if defect == "late":
            steps.remove(writes[-1])
        steps.append(deepcopy(writes[-1]))
        for index, op in enumerate(steps, start=len(ir["forward"])):
            op["op_id"] = index
        with pytest.raises(ValueError, match=defect):
            check(candidate)


def test_training_schedule_is_bound_to_both_traversals():
    from version.v8.scripts.generate_train_exec_plan_v8 import _build_plan, validate_plan

    ir = residual_training_graph()
    plan = _build_plan(ir, 2, "deterministic")
    assert plan["ops"][0]["op_id"] == plan["ops"][0]["layer"] == 0
    validate_plan(ir, plan)
    for defect in ("duplicate", "omitted", "phase", "geometry", "provider", "wiring"):
        candidate = deepcopy(plan)
        graph = deepcopy(ir)
        rows = candidate["ops"]
        if defect == "duplicate":
            rows.append(rows[-1])
        elif defect == "omitted":
            rows.pop()
        elif defect == "phase":
            rows[-1]["phase"] = "forward"
        elif defect == "geometry":
            rows[0]["dispatch"]["threads"] = 512
        elif defect == "provider":
            rows[-1]["kernel_id"] = rows[0]["kernel_id"]
        else:
            graph["backward"][1]["dataflow"]["inputs"]["input"]["tensor"] = "act.up"
        with pytest.raises(ValueError, match="training execution plan"):
            base.codegen.generate_c(graph, base.REGISTRY, exec_plan=candidate)


def test_training_route_requires_complete_bidirectional_oracle():
    import numpy as np
    from version.v8.scripts.performance_planner_v8 import verified_training_route
    from version.v8.scripts.xray_numerical_parity_v8 import training_inventory, XRayError

    ir = residual_training_graph()
    oracle = {name: np.ones(ir["tensors"][name]["shape"], "f4") for name in training_inventory(ir)}
    # Synthetic timings exercise admission only and carry no performance claim.
    times = {phase: ([10.] * 10, [8.] * 10) for phase in ("forward", "backward", "step")}

    def decide(candidate, reference=oracle, measurements=times):
        return verified_training_route(ir, oracle, candidate, reference, measurements)

    assert decide(deepcopy(oracle))["promote"]
    for key in ("act.bridge", "grad.act.act.up", "grad.weight.up", "aux.loss"):
        candidate = deepcopy(oracle)
        candidate[key].flat[0] += 1
        verdict = decide(candidate)
        assert not verdict["promote"]
        assert verdict["candidate"]["first_divergence"] == key
        assert not decide(oracle, candidate)["promote"]
        candidate[key].flat[0] = np.nan
        with pytest.raises(XRayError, match="nonfinite"):
            decide(candidate)
        del candidate[key]
        with pytest.raises(XRayError, match="checkpoint mismatch"):
            decide(candidate)
    slower = dict(times, backward=([10.] * 10, [12.] * 10))
    assert not decide(oracle, measurements=slower)["promote"]
