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


@pytest.mark.parametrize("name", sorted(path.stem for path in (V8 / "circuits").glob("*.json")))
def test_all_builtin_circuit_sites(catalog, name):
    circuit = _expand_numerical_operations(_load_builtin_template_doc(name))
    check_circuit_reductions(circuit, catalog)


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
    assert missing_reductions(circuit, catalog) == {"layer.body.dense custom_norm rmsnorm_forward": 1}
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


@pytest.mark.parametrize("name", ["audio_transformer_encoder", "embedded_probe"])
def test_unbound_reduction_fails_during_lowering(tmp_path, name):
    from tests.test_v8_audio_encoder_contract import build_ir, _make_audio_encoder_manifest

    manifest = _make_audio_encoder_manifest()
    manifest["template"].update(name=name, checked_native_entry=True)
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
    ("attention_packed_scalar_fp64", "attention_ranges_checked_bf16"),
    ("attention_packed_tree64", "attention_ranges_checked_bf16_tree64"),
    ("linear_rows_no_bias_scalar_fp64", "linear_rows_checked_no_bias_f32"),
])
def test_shared_decision_reductions_require_exact_provider(operation, provider):
    from version.v8.decision.build_karpo_readout import build_circuit
    from version.v8.decision.nemotron_decision import build
    from version.v8.decision.packed_question_layout import PackedQuestionLayout

    if operation == "linear_rows_no_bias_scalar_fp64":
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


@pytest.fixture(scope="module")
def shared_plans():
    shared = resolver.load_json(V8 / "circuits/shared/numerical_operations.json")
    contracts = resolver.load_json(resolver.DEFAULT_CONTRACTS)
    catalog = resolver.load_kernel_capabilities(contracts=contracts)
    plans = {}
    for op, rule in shared.items():
        for phase, request in rule["phases"].items():
            args = ({"required_numerical_contracts": {op: rule}}, contracts, catalog, op, phase)
            if request["validation"] == "validated":
                plan = resolver.resolve_contract(*args, mode="production")
            else:
                with pytest.raises(resolver.ContractError, match="unvalidated contract"):
                    resolver.resolve_contract(*args, mode="production")
                plan = resolver.resolve_contract(*args, mode="bringup")
            plans[op, phase] = catalog["kernels"][plan["kernel"]["id"]]
    return shared, contracts["contracts"], plans


def test_global_shared_operations_reject_unplanned_aliases(shared_plans):
    """A direct binding cannot bypass a shared requirement, even during bring-up."""
    from dsl_compiler.graph_ir import _guard_unresolved_reduction

    shared, contracts, plans = shared_plans
    for provider in plans.values():
        for mode in ("bringup", "production"):
            with pytest.raises(RuntimeError, match="explicit numerical reduction plan"):
                _guard_unresolved_reduction(provider, contracts, shared, mode)


def test_diagnostic_builders_declare_shared_reductions(monkeypatch, shared_plans):
    """Check all pinned builders without weights, including graphs outside built-in inventory."""
    import importlib

    from dsl_compiler.reduction_preflight import operation_sites
    from version.v8.scripts.export_diagnostic_circuit_v8 import build_named_graph, catalog, verify_snapshot

    _, _, plans = shared_plans
    operations = {}
    for (op, phase), provider in plans.items():
        if phase == "prefill":
            operations.setdefault(provider["id"], set()).add(op)
    for folder in ("decision", "tts", "scripts"):
        monkeypatch.syspath_prepend(str(V8 / folder))
    for name, recipe in catalog().items():
        source = V8 / recipe["builder"]
        builder = importlib.import_module("version.v8." + recipe["builder"][:-3].replace("/", ".")
                                          if "entry" in recipe else source.stem)
        assert Path(builder.__file__).resolve() == source
        graph = build_named_graph(recipe) if "entry" in recipe else builder.build_circuit()
        for block, section, node in operation_sites(graph):
            provider = node.get("kernel")
            if provider in operations:
                assert node["op"] in operations[provider], (
                    f"{name} {block}.{section} {node.get('id')} binds {provider} "
                    f"without declaring one of {sorted(operations[provider])}"
                )
        verify_snapshot(graph, name)
        if hasattr(builder, "SNAPSHOT_SHA256"):
            assert builder.SNAPSHOT_SHA256 == recipe["sha256"], name


@pytest.mark.parametrize("name", ["qwen36vl", "cohere_compass"])
def test_component_reductions_use_exact_source_block(catalog, name):
    parent = _load_builtin_template_doc(name)
    expected = {}
    for ref in parent["components"].values():
        child = _expand_numerical_operations(_load_builtin_template_doc(ref["circuit"]))
        expected.update(missing_reductions(child, catalog))
    assert missing_reductions(parent, catalog) == expected
    parent["block_types"]["decoder"]["footer"] = ["rmsnorm"]
    with pytest.raises(RuntimeError, match="component block drift"):
        missing_reductions(parent, catalog)


def test_checked_pairs_resolve_to_declared_provider():
    pairs = resolver.load_json(V8 / "circuits/shared/checked_graph.json")
    contracts = resolver.load_json(resolver.DEFAULT_CONTRACTS)
    catalog = resolver.load_kernel_capabilities(contracts=contracts)
    for op, providers in pairs.items():
        for kernel, rule in providers.items():
            node = {"op": op, "kernel": kernel}
            circuit = _expand_numerical_operations({"block_types": {"block": {"body": [node]}}})
            assert rule["template_ops"] == [op]
            for phase in rule["phases"]:
                plan = resolver.resolve_contract(circuit, contracts, catalog, op, phase)
                assert plan["kernel"]["id"] == kernel
                assert plan["kernel"]["interface_call_abi"] == "validated"


def test_checked_pair_cannot_cover_alias_or_wrong_phase(catalog):
    node = {"op": "audio_conv1d_checked", "kernel": "audio_conv1d_checked_channel_major_f32"}
    circuit = {"checked_native_entry": True, "block_types": {"block": {"body": [node]}}}
    expanded = _expand_numerical_operations(circuit)
    check_circuit_reductions(expanded, catalog, phase="prefill")
    with pytest.raises(RuntimeError, match="audio_conv1d_checked"):
        check_circuit_reductions(expanded, catalog, phase="decode")
    node["op"] = "custom_conv"
    with pytest.raises(RuntimeError, match="custom_conv"):
        check_circuit_reductions(_expand_numerical_operations(circuit), catalog, phase="prefill")


def test_storage_reductions_match_each_phase_and_detect_drift(catalog):
    from dsl_compiler.reduction_preflight import (
        bind_storage_reduction, offered_reductions, storage_reductions,
    )

    providers = {row["id"]: row for row in catalog}
    groups = resolver.load_json(V8 / "circuits/shared/storage_reductions.json")["groups"]
    for group, phases in groups.items():
        op = "out_proj" if group == "projection" else group
        circuit = {"storage_reductions": {group: [op]}}
        for phase, choices in phases.items():
            bindings = storage_reductions(circuit, phase)
            for family, accepted in choices.items():
                observed = set()
                for provider in catalog:
                    if provider["op"] != family:
                        continue
                    offered = offered_reductions(provider, phase)
                    if not any(cid in accepted for cid in offered):
                        continue
                    row = {"op": op, "kernel": provider["id"]}
                    bind_storage_reduction(row, provider, bindings, phase)
                    observed.add(row["resolved_storage_reduction"]["contract_id"])
                assert observed == set(accepted), (group, phase, family)
                with pytest.raises(RuntimeError, match="HARD CIRCUIT REDUCTION FAULT"):
                    bind_storage_reduction({"op": op, "kernel": "changed"},
                                           {"op": family, "numerical_contract": "different"},
                                           bindings, phase)
    decode = storage_reductions(_load_builtin_template_doc("llama"), "decode")
    with pytest.raises(RuntimeError, match="out_proj.decode"):
        bind_storage_reduction({"op": "out_proj", "kernel": "gemm_nt_q5_k"},
                               providers["gemm_nt_q5_k"], decode, "decode")


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_quantized_hybrid_projections_require_active_reductions(catalog, phase):
    # A phase-agnostic inventory can count inactive BF16 oracle contracts.
    config = dict(arch="qwen38", model_type="qwen38", dtype="fp32",
                  prefer_q8_0_contract=True, recurrent_qkv_weight_dtype="q6_k")
    circuit = _expand_numerical_operations(_load_builtin_template_doc("qwen38"), config)
    check_circuit_reductions(circuit, catalog, phase=phase, config=config)
    for op in ("k_proj", "recurrent_gate_proj", "mlp_down", "logits"):
        broken = json.loads(json.dumps(circuit))
        broken["storage_reductions"]["projection"].remove(op)
        with pytest.raises(RuntimeError, match=op):
            check_circuit_reductions(broken, catalog, phase=phase, config=config)
