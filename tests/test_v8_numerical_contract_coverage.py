"""Nightly regression for exact arithmetic selection, including inherited circuits."""

import json
from pathlib import Path
import sys
import pytest

V8 = Path(__file__).resolve().parents[1] / "version/v8"
sys.path[:0] = [str(V8.parent.parent), str(V8), str(V8 / "scripts")]
from dsl_compiler.configuration import _load_builtin_template_doc
from version.v8.scripts import resolve_numerical_execution_contracts_v8 as resolver
from version.v8.scripts import resolve_attention_contracts_v8 as attention
from dsl_compiler.configuration import _expand_numerical_operations, _resolve_manifest_numerical_contracts


@pytest.fixture(scope="module")
def catalog():
    return resolver.load_json(resolver.DEFAULT_CONTRACTS), resolver.load_kernel_capabilities()


@pytest.mark.parametrize("builder", ["build_kokoro_waveform_circuit", "build_kokoro_runtime_waveform_circuit"])
def test_kokoro_authoring_bytes(builder, monkeypatch):
    from importlib import import_module

    monkeypatch.syspath_prepend(str(V8 / "tts"))
    module = import_module(builder)
    expected = (json.dumps(module.build_circuit(), indent=2) + "\n").encode()
    assert module.OUTPUT.read_bytes() == expected


@pytest.mark.parametrize("suffix", ["waveform_bounded", "runtime_waveform_bounded"])
def test_kokoro_interface(catalog, suffix):
    circuit = _load_builtin_template_doc("kokoro_" + suffix)
    op = "feature_concat_broadcast_rows"
    plan = resolver.resolve_contract(circuit, *catalog, operation=op, phase="prefill", mode="production")
    assert plan["kernel"]["id"] == "feature_concat_broadcast_rows_f32"
    del circuit["required_numerical_contracts"][op]["operation_interface"]
    with pytest.raises(resolver.ContractError, match="2 kernels"):
        resolver.resolve_contract(circuit, *catalog, operation=op, phase="prefill")


@pytest.mark.parametrize(
    "kernel,precision",
    [("rmsnorm_rows_checked_f32", "fp32"), ("rmsnorm_f32_square_f64_sum_rows_checked", "fp64")],
)
def test_rmsnorm_reductions(catalog, kernel, precision):
    contracts, providers = catalog
    (cap,) = providers["kernels"][kernel]["capabilities"]
    contract = contracts["contracts"][cap["contract_id"]]
    assert cap["arithmetic"]["partial_accumulator"] == contract["compute"]["accumulator"] == precision
    assert contract["reduction"]["order"] == "left_to_right"


BASELINE = V8.parent.parent / "tests/fixtures/v8_numerical_coverage.tsv"


def coverage():
    """Use both compiler resolvers without bypassing schema or production checks."""
    yield "circuit\toperation\tphase\tcontract\tprovider\tmode"
    sources = {"required_contracts": attention, "required_numerical_contracts": resolver}
    catalogs = {m: (m.load_json(m.DEFAULT_CONTRACTS), m.load_kernel_capabilities()) for m in sources.values()}
    for path in sorted((V8 / "circuits").glob("*.json")):
        doc = _expand_numerical_operations(_load_builtin_template_doc(path.stem))
        if not any(doc.get(key) for key in sources):
            yield path.stem + "\t-\t-\t-\t-\tundeclared"
        for key, m in sources.items():
            for op, rule in sorted(doc.get(key, {}).items()):
                for phase in sorted(rule["phases"]):
                    args = dict(operation=op, phase=phase, source_circuit_path=path)
                    mode = "production"
                    try:
                        p = m.resolve_contract(doc, *catalogs[m], mode=mode, **args)
                    except m.ContractError as exc:
                        if "unvalidated contract" not in str(
                            exc
                        ) and "Production contract resolution rejected" not in str(exc):
                            raise
                        mode = "bringup"
                        p = m.resolve_contract(doc, *catalogs[m], mode=mode, **args)
                    cid = (p.get("contract") or p["reduction"])["id"]
                    yield "\t".join([path.stem, op, phase, cid, p["kernel"]["id"], mode])


def reduction_maps():
    """Inventory every provider of an op with at least one registered reduction."""
    registry = resolver.load_json(resolver.DEFAULT_CONTRACTS)
    providers = resolver.load_kernel_capabilities(contracts=registry)["kernels"]
    attention_maps = attention.load_kernel_capabilities()["kernels"]
    registered = {}
    nonreducing = {}
    for name, provider in providers.items():
        for cap in provider["capabilities"]:
            cid = cap["contract_id"]
            phases = ",".join(sorted(cap["phases"]))
            entry = f"{cid}/{phases}/{cap['status']}"
            if registry["contracts"][cid]["reduction"]["kind"] == "none":
                nonreducing.setdefault(name, []).append("no_reduction:" + entry)
            else:
                registered.setdefault(name, []).append(entry)
    for name, provider in attention_maps.items():
        for cid, cap in provider.get("supported_reductions", {}).items():
            registered.setdefault(name, []).append(f"{cid}/{provider['mode']}/{cap['status']}")
    maps = {}
    for path in sorted((V8 / "kernel_maps").glob("*.json")):
        provider = resolver.load_json(path)
        if provider.get("id") and provider.get("op"):
            assert provider["id"] not in maps, path.name
            maps[provider["id"]] = provider["op"]
    governed = {maps[name] for name in registered}
    yield "operation\tprovider\tcontract/phase/status"
    for name, op in sorted(maps.items(), key=lambda pair: (pair[1], pair[0])):
        if op in governed:
            entries = registered.get(name, nonreducing.get(name, ["undeclared"]))
            yield "\t".join([op, name, " ".join(sorted(entries))])


def test_registered_reduction_map_coverage():
    assert list(reduction_maps()) == BASELINE.with_name("v8_reduction_maps.tsv").read_text().splitlines()


def test_repository_contract_coverage():
    assert list(coverage()) == BASELINE.read_text().splitlines()


def test_production_attention_cannot_use_bringup():
    manifest = {
        "template": _load_builtin_template_doc("gemma4"),
        "config": {"numerical_contract_mode": "production"},
    }
    with pytest.raises(RuntimeError, match="Production contract resolution rejected"):
        _resolve_manifest_numerical_contracts(manifest, "prefill")


def test_unresolved_reduction_and_arithmetic_mutation(catalog):
    from dsl_compiler.graph_ir import _guard_unresolved_reduction
    from copy import deepcopy

    contracts, providers = catalog
    registry = contracts["contracts"]
    provider = providers["kernels"]["rmsnorm_rows_checked_f32"]
    cap = deepcopy(provider["capabilities"][0])
    cap["arithmetic"]["partial_accumulator"] = "fp64"
    with pytest.raises(resolver.ContractError, match="arithmetic metadata disagrees"):
        resolver._validate_capability_against_contract(provider["id"], cap, registry[cap["contract_id"]])
    with pytest.raises(RuntimeError, match="reduction plan"):
        _guard_unresolved_reduction(provider, registry, {provider["op"]: {}}, "bringup")
    with pytest.raises(RuntimeError, match="reduction plan"):
        _guard_unresolved_reduction(
            providers["kernels"]["linear_rows_checked_f32"], registry, {}, "production"
        )
    with pytest.raises(RuntimeError, match="reduction plan"):
        _guard_unresolved_reduction(
            {"id": "attention", "supported_reductions": {"ordered": {}}}, registry, {}, "production"
        )


def test_xray_reduction_precedes_tensor_comparison():
    from version.v8.scripts.xray_numerical_parity_v8 import _metadata_fault

    def entry(dtype):
        return dict(
            checkpoint_id="unrelated_name",
            storage_dtype="fp32",
            resolved_contract_id=f"rmsnorm_checked_fp32_square_{dtype}_sum",
        )

    assert _metadata_fault(entry("fp32"), entry("fp64"), []) == (
        "REDUCTION_CONTRACT_MISMATCH",
        "resolved_contract_id",
    )


def test_shared_replay_matches_resolver_and_rejects_stale_checkpoint(catalog):
    from dsl_compiler.configuration import _graph_ir_contract_metadata
    from version.v8.scripts.codegen_checked_calls_v8 import (
        CheckedCallCodegenError, _verify_numerical_binding,
    )

    registry, providers = catalog
    shared = resolver.load_json(V8 / "circuits/shared/numerical_operations.json")
    for name, rule in shared.items():
        for phase in rule["phases"]:
            plan = resolver.resolve_contract(
                {"required_numerical_contracts": {name: rule}}, registry, providers,
                operation=name, phase=phase,
            )
            kernel = resolver.load_json(V8 / "kernel_maps" / (plan["kernel"]["id"] + ".json"))
            call = dict(op=name, function=plan["kernel"]["function"],
                        required_contract=plan["requirements"],
                        resolved_contract=_graph_ir_contract_metadata(plan))
            args = call, kernel, phase, shared, registry["contracts"]
            _verify_numerical_binding(*args)
            del call["resolved_contract"]["checkpoint"]
            with pytest.raises(CheckedCallCodegenError, match="numerical contract.*checkpoint"):
                _verify_numerical_binding(*args)


def test_generated_reductions(tmp_path):
    import json
    import numpy as np
    from version.v8.scripts.checked_circuit_authoring_v8 import Graph
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    width = 512
    graph = Graph("ordered_reductions", 1, width, 1, width)
    weight = graph.weight("gamma", width)
    for op, precision in [
        ("rmsnorm_rows_checked", "fp32"),
        ("rmsnorm_f32_square_f64_sum_rows_checked", "fp64"),
    ]:
        graph.op(
            precision,
            op,
            None,
            {"input": "external:input"},
            width,
            dict(
                input_elements=width,
                input_stride=width,
                gamma_elements=width,
                output_elements=width,
                output_stride=width,
                rows=1,
                width=width,
            ),
            refs={"gamma": weight},
            R=1,
            C=width,
            eps=1e-5,
        )
        assert "kernel" not in graph.ops[-1]
    graph.finish()
    gamma = np.linspace(0.7, 1.4, width, dtype=np.float32)
    fn, arena, view, lib = compile_checked_weight_graph(
        tmp_path, graph.circuit, {"gamma": gamma}, graph.weights
    )
    from version.v8.scripts.validate_generated_entry_v8 import validate_entry

    trace = validate_entry(graph.circuit, tmp_path)
    assert [call["contract"] for call in trace["calls"]] == [
        "rmsnorm_checked_fp32_square_fp32_sum",
        "rmsnorm_checked_fp32_square_fp64_sum",
    ]
    swapped = (tmp_path / "generated.c").read_text().replace(
        "status = rmsnorm_f32_square_f64_sum_rows_checked(", "status = rmsnorm_rows_checked_f32("
    )
    with pytest.raises(ValueError, match="structure: call 1"):
        validate_entry(graph.circuit, tmp_path, source=swapped)

    x = np.ones((1, width), dtype=np.float32)
    x[0, 0] = 4096
    view("input")[:] = x
    assert fn(arena, len(arena)) == 0
    for call, dtype in zip(
        json.loads((tmp_path / "call.json").read_text())["operations"], (np.float32, np.float64), strict=True
    ):
        precision = call["template_op_id"]
        resolved = call["resolved_contract"]
        assert resolved["resolved_contract_id"] == f"rmsnorm_checked_fp32_square_{precision}_sum"
        assert resolved["kernel_id"] == call["call_abi"]["kernel_id"]
        total = np.add.accumulate(x * x, axis=1, dtype=dtype)[:, -1:]
        mean = (total / dtype(width)).astype(np.float32)
        expected = (x * (np.float32(1) / np.sqrt(mean + np.float32(1e-5)))) * gamma
        np.testing.assert_array_equal(view(precision).view(np.uint32), expected.view(np.uint32))
    assert not np.array_equal(view("fp32"), view("fp64"))
    from version.v8.scripts.codegen_checked_calls_v8 import CheckedCallCodegenError, emit_checked_calls

    # Replaying saved call IR must not bypass the compiler's numerical decision.
    for mutation in ("missing", "accumulator", "id"):
        plan = json.loads((tmp_path / "call.json").read_text())
        first = plan["operations"][0]
        if mutation == "missing":
            del first["resolved_contract"]
        elif mutation == "accumulator":
            first["resolved_contract"]["semantics"]["reduction"]["partial_accumulator"] = "fp64"
        else:
            first["resolved_contract"]["resolved_contract_id"] = "rmsnorm_checked_fp32_square_fp64_sum"
        with pytest.raises(CheckedCallCodegenError, match="numerical contract"):
            emit_checked_calls(plan, V8.parent.parent)

    for path, value in (
        ("operation", "unrelated"),
        ("checkpoint.id", "wrong.checkpoint"),
        ("checkpoint.producer", "stale"),
        ("checkpoint.axis_names", ["channel", "token"]),
        ("implementation.isa_dispatch", "unrelated"),
        ("implementation.threading.reduction_order_effect", "unknown"),
        ("interface_call_abi", "unchecked"),
        ("selector", "wrong"),
    ):
        plan = json.loads((tmp_path / "call.json").read_text())
        record = plan["operations"][0]["resolved_contract"]
        *parents, field = path.split(".")
        for parent in parents:
            record = record[parent]
        record[field] = value
        with pytest.raises(CheckedCallCodegenError, match=f"numerical contract.*{path.split('.')[0]}"):
            emit_checked_calls(plan, V8.parent.parent)

    graph.ops[0]["kernel"] = "rmsnorm_f32_square_f64_sum_rows_checked"
    (tmp_path / "wrong").mkdir()
    with pytest.raises(RuntimeError, match="conflicts with|HARD CIRCUIT KERNEL FAULT"):
        compile_checked_weight_graph(tmp_path / "wrong", graph.circuit, {"gamma": gamma}, graph.weights)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", action="store_true", help="list providers in reduction families")
    args = parser.parse_args()
    print("\n".join(reduction_maps() if args.maps else coverage()))
