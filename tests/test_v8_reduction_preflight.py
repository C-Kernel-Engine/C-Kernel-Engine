"""Inventory and adversarial lowering checks for model-independent reduction coverage."""

import json
import sys
from pathlib import Path

import pytest

V8 = Path(__file__).resolve().parents[1] / "version/v8"
sys.path[:0] = [str(V8.parent.parent), str(V8), str(V8 / "scripts")]
from dsl_compiler.configuration import _load_builtin_template_doc, _expand_numerical_operations
from dsl_compiler.reduction_preflight import check_circuit_reductions, missing_reductions
from version.v8.scripts import resolve_numerical_execution_contracts_v8 as resolver


@pytest.fixture(scope="module")
def catalog():
    return json.loads((V8 / "kernel_maps/KERNEL_REGISTRY.json").read_text())["kernels"]


def test_all_builtin_circuit_sites(catalog):
    actual = {}
    for path in sorted((V8 / "circuits").glob("*.json")):
        circuit = _expand_numerical_operations(_load_builtin_template_doc(path.stem))
        missing = missing_reductions(circuit, catalog)
        if missing:
            actual[path.stem] = missing
        check_circuit_reductions(circuit, catalog)
    assert actual == resolver.load_json(V8 / "contracts/legacy_reduction_sites.json")


@pytest.mark.parametrize("name", ["unknown_architecture", "another_new_family"])
def test_new_circuit_cannot_inherit_an_unbound_provider(name, catalog):
    circuit = {
        "name": name,
        "block_types": {
            "layer": {
                "body": {"ops_by_kind": {"dense": [{"op": "custom_norm", "kernel": "rmsnorm_forward"}]}}
            }
        },
    }
    with pytest.raises(RuntimeError, match=r"custom_norm.*rmsnorm_forward.*required_numerical_contracts"):
        check_circuit_reductions(circuit, catalog)


def test_new_site_in_existing_circuit_fails(catalog):
    circuit = _load_builtin_template_doc("llama")
    circuit["block_types"]["extra"] = {"footer": [{"op": "lost", "kernel": "layernorm_forward"}]}
    with pytest.raises(RuntimeError, match="lost"):
        check_circuit_reductions(circuit, catalog)


@pytest.mark.parametrize("op", ["attention_packed_tree64", "attention_ordered_value", "attention_pair_value"])
def test_attention_variants_select_uniquely(op):
    shared = resolver.load_json(V8 / "circuits/shared/numerical_operations.json")
    plan = resolver.resolve_contract(
        {"required_numerical_contracts": {op: shared[op]}},
        resolver.load_json(resolver.DEFAULT_CONTRACTS),
        resolver.load_kernel_capabilities(),
        op,
        "prefill",
    )
    assert plan["contract"]["semantics"]["operator_family"] == "attention"
    assert plan["kernel"]["interface_call_abi"] == "validated"


def test_unbound_reduction_fails_during_lowering(tmp_path):
    from tests.test_v8_audio_encoder_contract import build_ir, _make_audio_encoder_manifest

    manifest = _make_audio_encoder_manifest()
    manifest["template"]["block_types"]["audio_encoder"]["body"]["ops"].append(
        {"id": "rogue", "op": "unbound_projection", "kernel": "gemm_nt_f32_llama_production"}
    )
    with pytest.raises(
        RuntimeError, match="unbound_projection.*gemm_nt_f32_llama_production.*required_numerical_contracts"
    ):
        build_ir.build_ir1_direct(manifest, tmp_path / "manifest.json", mode="prefill")


def test_new_circuit_wrong_phase_is_unbound(catalog):
    circuit = _expand_numerical_operations(
        {"name": "new", "block_types": {"stage": {"body": ["attention_pair_value"]}}}
    )
    check_circuit_reductions(circuit, catalog, phase="prefill")
    with pytest.raises(RuntimeError, match="attention_pair_value"):
        check_circuit_reductions(circuit, catalog, phase="decode")


def test_composites_require_children_with_phase_contracts(catalog):
    from dsl_compiler.reduction_preflight import component_references

    for name, children in {
        "cohere_compass": ["cohere_compass_text", "cohere_compass_vision"],
        "qwen36vl": ["qwen35", "qwen3_vl_vision"],
        "gemma4_speculative_pair": ["gemma4", "gemma4_assistant"],
    }.items():
        doc = _load_builtin_template_doc(name)
        assert component_references(doc) == children
        check_circuit_reductions(doc, catalog)
    with pytest.raises(RuntimeError, match="missing child"):
        check_circuit_reductions({"components": {"invalid": {"circuit": "missing_child"}}}, catalog)


def test_inactive_selector_does_not_cover_an_active_reduction(catalog):
    doc = _expand_numerical_operations(
        {"name": "new", "block_types": {"block": {"footer": ["attention_pair_value"]}}}
    )
    doc["required_numerical_contracts"]["attention_pair_value"]["selector"] = {
        "config_equals": {"dtype": "bf16"}
    }
    with pytest.raises(RuntimeError, match="attention_pair_value"):
        check_circuit_reductions(doc, catalog, phase="prefill", config={"dtype": "fp32"})


@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_logical_matmul_requires_a_reduction_without_provider_pin(phase, catalog):
    circuit = {"name": "new", "block_types": {"block": {"body": ["q_proj"]}}}
    with pytest.raises(RuntimeError, match="q_proj"):
        check_circuit_reductions(circuit, catalog, phase=phase)


@pytest.mark.parametrize("operation,provider", [
    ("attention_ranges_checked", "attention_ranges_checked_bf16"),
    ("attention_packed_tree64", "attention_ranges_checked_bf16_tree64"),
    ("linear_rows_checked_no_bias", "linear_rows_checked_no_bias_f32"),
])
def test_shared_decision_reductions_require_exact_provider(operation, provider):
    from version.v8.decision.build_karpo_readout import build_circuit
    from version.v8.decision.nemotron_decision import build
    from version.v8.decision.packed_question_layout import PackedQuestionLayout

    if operation == "linear_rows_checked_no_bias":
        graph, _, _ = build_circuit(2, width=16, labels=4)
    else:
        layout = PackedQuestionLayout((0, 1), (0, 1), ((0, 2, 2, 2),) * 2, (), (("a", 1, ()),))
        cfg = dict(hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                   head_dim=64, intermediate_size=256, num_hidden_layers=1, rms_norm_eps=1e-5)
        graph = build(cfg, layout, 2, 3, tree64=operation == "attention_packed_tree64").graph
    circuit = _expand_numerical_operations(graph)
    assert set(circuit["required_numerical_contracts"]) == {operation}
    contracts = resolver.load_json(resolver.DEFAULT_CONTRACTS)
    kernels = resolver.load_kernel_capabilities()
    plan = resolver.resolve_contract(circuit, contracts, kernels, operation, "prefill", mode="production")
    assert plan["kernel"]["id"] == provider
    assert plan["kernel"]["interface_call_abi"] == "validated"
    # Other implementations of the same mathematical operation must not substitute.
    del kernels["kernels"][provider]
    with pytest.raises(resolver.ContractError, match="resolved to 0 kernels"):
        resolver.resolve_contract(circuit, contracts, kernels, operation, "prefill")
