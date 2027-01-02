"""Nightly regression for exact arithmetic selection, including inherited circuits."""

import json
from pathlib import Path
import sys
import pytest

V8 = Path(__file__).resolve().parents[1] / "version/v8"
sys.path[:0] = [str(V8.parent.parent), str(V8), str(V8 / "scripts")]
from dsl_compiler.configuration import _load_builtin_template_doc
from version.v8.scripts import resolve_numerical_execution_contracts_v8 as resolver
from version.v8.scripts.contract_inventory_v8 import coverage, reduction_maps
from dsl_compiler.configuration import _resolve_manifest_numerical_contracts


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


def test_registered_reduction_map_coverage():
    assert list(reduction_maps()) == BASELINE.with_name("v8_reduction_maps.tsv").read_text().splitlines()


def test_repository_contract_coverage():
    assert list(coverage()) == BASELINE.read_text().splitlines()


def test_production_attention_cannot_use_bringup():
    manifest = {
        "template": _load_builtin_template_doc("gemma4"),
        "config": {"numerical_contract_mode": "production"},
    }
    _resolve_manifest_numerical_contracts(manifest, "prefill")
    # Downgrade an actual selected phase, independent of the current baseline.
    manifest["template"] = _load_builtin_template_doc("gemma4")
    request = manifest["template"]["required_contracts"]["decoder.attention.gemma4_full"]
    request["phases"]["prefill"]["validation"] = "observed"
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


def test_generated_position_variants(tmp_path):
    """Exercise both in-place ABIs on an affine grid with exact half steps."""
    import numpy as np
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    positions = np.arange(12, dtype="f4").reshape(4, 3)
    expected = np.array([1 + 3*y + 1.5*x + c for y in range(3)
                         for x in range(3) for c in range(3)], dtype="f4")
    params, calls, args, outputs = [], [], [], []
    for tag, suffix in (("ratio", ""), ("divide", "_ggml")):
        x = np.ones(27, dtype="f4")
        outputs.append(x)
        call, operands = _provider_call(
            tag, "position_embeddings_add_tiled_2d_align_corners" + suffix,
            dict(x=("float *", x), position_embd=("const float *", positions),
                 grid_h=("int", 3), grid_w=("int", 3), embed_dim=("int", 3),
                 merge_size=("int", 1), source_grid_size=("int", 2)), params)
        calls.append(call)
        args.extend(operands)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_vision_position", "params": params},
        calls, mode="prefill", provider_warnings="report",
    )
    assert run(*args) == 0
    for output in outputs:
        np.testing.assert_array_equal(output, expected)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", action="store_true", help="list providers in reduction families")
    args = parser.parse_args()
    print("\n".join(reduction_maps() if args.maps else coverage()))


@pytest.mark.parametrize("name", [
    "qwen2", "qwen3", "ministral3", "mixtral", "laguna", "nemotron_h",
    "gemma4_vision", "instella_moe",
])
def test_normalization_phase_providers(catalog, name):
    circuit = _load_builtin_template_doc(name)
    phases = ["prefill"] if name == "gemma4_vision" else ["prefill", "decode"]
    operations = ["rmsnorm"]
    if name in {"qwen3", "laguna", "gemma4_vision"}:
        operations = ["qk_norm"] if name == "gemma4_vision" else ["rmsnorm", "qk_norm"]
    if name == "instella_moe":
        operations.append("kv_a_layernorm")
    for op in operations:
        for phase in phases:
            plan = resolver.resolve_contract(circuit, *catalog, op, phase, mode="production")
            if name == "instella_moe":
                stride = "strided_" if op == "kv_a_layernorm" else ""
                expected = f"rmsnorm_forward_{stride}pytorch_bf16_storage"
            else:
                suffix = "_parallel_prefill" if phase == "prefill" else ""
                expected = f"{op}_forward_llama_production{suffix}"
            assert plan["kernel"]["id"] == expected
            assert plan["kernel"]["interface_call_abi"] == "validated"


def test_position_geometry_follows_the_selected_arithmetic(catalog):
    contracts, providers = catalog
    circuit = json.loads((V8 / "circuits" / "qwen3_vl_vision.json").read_text())
    operation = "vision.frontend.position.fp32.align_corners"
    request = circuit["required_numerical_contracts"][operation]["phases"]["prefill"]
    assert request["contract_id"] == "fp32_tiled_2d_align_corners_ggml_divide_fma"
    base = "position_embeddings_add_tiled_2d_align_corners"
    for contract, function, coordinate, corners in (
        ("fp32_tiled_2d_align_corners_contracted", base, "multiply_source_ratio", "weighted_row_major"),
        ("fp32_tiled_2d_align_corners_ggml_divide_fma", base + "_ggml",
         "divide_destination_ratio", "horizontal_then_fma"),
    ):
        request["contract_id"] = contract
        plan = resolver.resolve_contract(circuit, contracts, providers, operation, "prefill", mode="production")
        assert plan["kernel"]["function"] == function
        doc = json.loads((V8 / "kernel_maps" / (function + ".json")).read_text())
        assert doc["execution_geometry"] == {
            "schema_version": 1, "kind": "tiled_bilinear", "selection": "internal",
            "numerical_contract": contract, "required_isa": [], "traversal": "merged_tile_order",
            "contiguous_axis": "embedding", "reduction_axes": ["corners"], "split_reduction": False,
            "coordinate_schedule": coordinate, "corner_schedule": corners,
        }
        # A different interpolation is never a fallback, even with an identical ABI.
        unavailable = dict(providers, kernels={k: v for k, v in providers["kernels"].items()
                                               if k != function})
        with pytest.raises(resolver.ContractError, match="HARD CONTRACT FAULT"):
            resolver.resolve_contract(circuit, contracts, unavailable, operation, "prefill", mode="production")


def test_flash_schedules_are_explicit_and_do_not_replace_each_other():
    from version.v8.scripts import resolve_attention_contracts_v8 as attention

    circuit = json.loads((V8 / "circuits/qwen35.json").read_text())
    registry = attention.load_json(attention.DEFAULT_CONTRACTS)
    providers = attention.load_kernel_capabilities()
    operation = "decoder.attention_bf16_pytorch"
    original = "bf16_pytorch_cpu_flash"
    for phase, rows in (("prefill", 64), ("decode", 1)):
        requires = circuit["required_contracts"][operation]["phases"][phase]["requires"]
        assert requires["numerics.attention_reduction"] == original
        for suffix, selector, exponent, count in (
            ("", "", "fexp_u20", 2),
            ("_exp_u20_single", "_28", "exp_u20", 1),
            ("_fexp_u20_single", "_212", "fexp_u20", 1),
        ):
            name = original + suffix
            requires["numerics.attention_reduction"] = name
            plan = attention.resolve_contract(circuit, registry, providers, operation=operation,
                                              phase=phase, mode="bringup")
            kernel = plan["kernel"]
            assert kernel["selector"] == "CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH" + selector
            doc = json.loads((V8 / "kernel_maps" / (kernel["id"] + ".json")).read_text())
            geometry = doc["execution_geometry"]
            assert (geometry["query_rows"], geometry["key_tile"], geometry["lanes"]) == (rows, 512, 16)
            assert geometry["schedules"][name] == {"exponential": exponent, "sum_vectors": count}
            assert geometry["selection"] == "internal"
            assert kernel["implementation_status"] == ("observed" if suffix else "validated")
