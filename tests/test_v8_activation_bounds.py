"""Corrupt one physical binding at a time before native code generation."""

import pytest

from version.v8.dsl_compiler.circuits import (
    _validate_lowered_activation_memory as validate,
)


@pytest.fixture
def layout():
    return {
        "memory": {
            "arena": {"mode": "region", "activations_base": 64, "total_size": 1152},
            "weights": {"base_offset": 0, "size": 64},
            "activations": {
                "size": 1088,
                "buffers": [
                    {"name": "x", "offset": 0, "abs_offset": 64, "size": 512},
                    {"name": "y", "offset": 512, "abs_offset": 576, "size": 576},
                ],
            },
        }
    }


def copy():
    return {
        "op": "residual_save",
        "layer": 0,
        "params": {"_memcpy_bytes": 512},
        "activations": {"src": {"buffer": "x", "activation_offset": 0}},
        "outputs": {"dst": {"buffer": "y", "activation_offset": 512}},
    }


def quant(fmt="q8_k"):
    elements, size = {"q8_k": (256, 292), "q8_0": (32, 34)}[fmt]
    return {
        "op": "quantize_input",
        "layer": 0,
        "params": {"rows": 1, "_input_dim": elements},
        "resolved_codegen_capability": {
            "operator_family": "activation_quantization",
            "output_storage": {
                "format": fmt,
                "block_elements": elements,
                "block_bytes": size,
            },
        },
        "outputs": {"output": {"buffer": "y", "activation_offset": 512}},
    }


@pytest.mark.parametrize("operation", [copy, quant])
def test_zero_offset_is_not_a_missing_offset(layout, operation):
    op = operation()
    next(iter(op["outputs"].values()))["activation_offset"] = 0
    with pytest.raises(RuntimeError, match="offset"):
        validate({"operations": [op]}, layout)


def test_layer_zero_and_exact_end(layout):
    op = copy()
    op["outputs"]["dst"]["activation_offset"] = 576
    op["scratch"] = [{"name": "s", "buffer": "y", "scratch_offset": 512, "size": 64}]
    evidence = validate({"operations": [op, quant()]}, layout)
    assert [w["layer"] for w in evidence["writes"]] == [0, 0]
    assert evidence["scratch"][0]["layer"] == 0
    assert evidence["writes"][0]["available_bytes"] == 512


@pytest.mark.parametrize("field", ["activations", "outputs"])
@pytest.mark.parametrize(
    "binding",
    [
        {"buffer": "unknown", "activation_offset": 512},
        {"buffer": "y", "activation_offset": 1088},
        {"buffer": "y", "activation_offset": 511},
        {"buffer": "y"},
        {"buffer": "x", "activation_offset": False},
    ],
)
def test_general_bindings_must_start_in_owner(layout, field, binding):
    with pytest.raises(RuntimeError, match="HARD ACTIVATION"):
        validate({"operations": [{"op": "norm", field: {"port": binding}}]}, layout)


def test_copy_source_overruns_its_owner(layout):
    op = copy()
    op["activations"]["src"]["activation_offset"] = 1
    with pytest.raises(RuntimeError, match="src"):
        validate({"operations": [op]}, layout)


@pytest.mark.parametrize("fmt", ["q8_k", "q8_0"])
def test_invalid_block_geometry_cannot_understate_bytes(layout, fmt):
    op = quant(fmt)
    op["params"]["_input_dim"] *= 2
    op["resolved_codegen_capability"]["output_storage"]["block_elements"] *= 2
    with pytest.raises(RuntimeError, match="block_elements"):
        validate({"operations": [op]}, layout)


@pytest.mark.parametrize(
    "fault", ["duplicate", "absolute", "total", "weights", "packed", "negative"]
)
def test_inconsistent_layout(layout, fault):
    mem = layout["memory"]
    x, y = mem["activations"]["buffers"]
    if fault == "duplicate":
        y["name"] = "x"
    elif fault == "absolute":
        y["abs_offset"] = 512
    elif fault == "total":
        mem["arena"]["total_size"] -= 1
    elif fault == "weights":
        mem["weights"]["size"] += 1
    elif fault == "packed":
        mem["arena"]["mode"] = "packed"
        for buf in (x, y):
            buf["offset"] = buf["abs_offset"]
        validate({"operations": []}, layout)
        mem["arena"]["total_size"] -= 1
    else:
        mem["arena"]["activations_base"] = -1
    with pytest.raises(RuntimeError, match="HARD ACTIVATION LAYOUT"):
        validate({"operations": []}, layout)


@pytest.mark.parametrize(
    "kind,layout_mode,expected",
    [
        ("gemm", "full", 512),
        ("gemm", "last", 256),
        ("gemv", "last", 256),
    ],
)
def test_projection_uses_abi_dimensions_and_physical_logits_rows(
    layout, kind, layout_mode, expected
):
    layout["config"] = {"logits_layout": layout_mode}
    dims = {"M": "_m", "N": "_output_dim"} if kind == "gemm" else {"M": "_output_dim"}
    kernel = {
        "id": "projection",
        "op": kind,
        "call_abi": {
            "params": [
                {"name": axis, "source": "dim:" + param} for axis, param in dims.items()
            ]
        },
        "outputs": [{"name": "out", "dtype": "fp32", "shape": list(dims)}],
    }
    registry = {"kernels": [kernel]}
    dst = {"buffer": "y", "activation_offset": 1088 - expected}
    lowered = {
        "operations": [
            {
                "op": "logits",
                "kernel": "projection",
                "params": {"_m": 2, "_output_dim": 64},
                "outputs": {"out": dst},
            }
        ]
    }
    result = validate(lowered, layout, registry)
    assert result["projection_write_count"] == result["output_address_count"] == 1
    assert result["writes"][0]["required_bytes"] == expected
    dst["activation_offset"] += 1
    with pytest.raises(RuntimeError, match="bytes are available"):
        validate(lowered, layout, registry)


def test_projection_follows_lower3_binding_ownership(layout):
    op = dict(
        op="q_proj",
        kernel="provider",
        function="project",
        params={"_output_dim": 145},
        outputs={"y": dict(buffer="y", activation_offset=512)},
    )
    kernel = dict(
        id="provider", op="gemv", outputs=[dict(name="y", shape=["M"], dtype="fp32")]
    )
    args = (
        {"operations": [op]},
        layout,
        {"kernels": [kernel]},
        {"project": {"params": [dict(name="M", source="dim:_output_dim")]}},
    )
    with pytest.raises(RuntimeError, match="writes 580 bytes"):
        validate(*args)
    op["resolved_contract"] = {}
    assert validate(*args)["projection_write_count"] == 0
    kernel["call_abi"] = {"params": [dict(name="M", source="dim:width")]}
    op["params"]["width"] = 128
    assert validate(*args)["writes"][0]["required_bytes"] == 512
