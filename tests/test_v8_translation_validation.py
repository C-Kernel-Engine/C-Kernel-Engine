"""Nightly independent checks on the checked-entry compiler, without checkpoint downloads."""

import json
from pathlib import Path
import pytest
from version.v8.scripts.validate_generated_entry_v8 import validate_entry
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.nemochonk_nano_v8 import router
from tests.nemochonk_oracle import compare_router


@pytest.fixture(scope="module")
def emitted(tmp_path_factory):
    import numpy as np

    folder = tmp_path_factory.mktemp("entry")
    graph, config, decl = router(3)
    rng = np.random.default_rng(42)
    weights = {name: rng.normal(0, 0.025, shape).astype("f4") for name, (shape, _) in decl.items()}
    runtime = compile_checked_weight_graph(folder, graph, weights, decl, source_config=config)
    return folder, graph, weights, runtime


def test_generated_router(emitted):
    folder, graph, weights, runtime = emitted
    result = validate_entry(graph, folder)
    assert len(result["calls"]) == 2
    assert compare_router(runtime, weights, 3)["matching_ids"] == 30


@pytest.mark.parametrize(
    "fault",
    ["swap", "omit", "duplicate", "comment", "wrong_buffer", "wrong_stride", "wrong_scale", "missing_guard"],
)
def test_generated_mutations(emitted, fault, tmp_path):
    folder, graph, _, _ = emitted
    original = (folder / "generated.c").read_text()
    a, b = [line for line in original.splitlines(True) if line.lstrip().startswith("status = ")]
    mutant = {
        "swap": original.replace(a, "@@").replace(b, a).replace("@@", b),
        "omit": original.replace(a, ""),
        "duplicate": original.replace(a, a + a),
        "comment": original.replace(a, "/*" + a + "*/"),
        "wrong_buffer": original.replace(b, b.replace("A_LOGITS", "A_HIDDEN")),
        "wrong_stride": original.replace(a, a.replace(", 3072,", ", 3071,", 1)),
        "wrong_scale": original.replace(b, b.rsplit(",", 1)[0] + ", 1.0f);\n"),
        "missing_guard": original.replace("if (status != 0) return status;", "", 1),
    }[fault]
    assert mutant != original
    error = {
        "wrong_buffer": "memory: call 1 logits",
        "wrong_stride": "argument: call 0 input_stride",
        "wrong_scale": "argument: call 1 route_scale",
        "missing_guard": "status:",
    }.get(fault, "structure:")
    with pytest.raises(ValueError, match=error):
        validate_entry(graph, folder, source=mutant)


def test_bad_layout(emitted):
    folder, graph, _, _ = emitted
    layout = json.loads((folder / "layout.json").read_text())
    buffers = {b["name"]: b for b in layout["memory"]["activations"]["buffers"]}
    buffers["logits"]["abs_offset"] = buffers["hidden"]["abs_offset"]
    with pytest.raises(ValueError, match="overlap"):
        validate_entry(graph, folder, layout=layout)


def test_real_providers_sanitized(emitted):
    import numpy as np
    from version.v8.scripts.validate_generated_entry_v8 import sanitize_entry

    folder, graph, weights, runtime = emitted
    compare_router(runtime, weights, 3)
    _, arena, view, _ = runtime
    output = [
        item
        for item in json.loads((folder / "layout.json").read_text())["memory"]["activations"]["buffers"]
        if item["name"] in ("logits", "indices", "route_weights")
    ]
    expected = bytes(arena)
    for item in output:
        view(item["name"]).fill(0)
    actual = sanitize_entry(graph, folder, arena)
    for item in output:
        span = slice(item["abs_offset"], item["abs_offset"] + item["size"])
        assert expected[span] == actual[span], item["name"]


@pytest.mark.parametrize(
    "fault,error",
    [
        ("missing_contract", "unconditional arithmetic contract"),
        ("missing_producer", "missing producer"),
        ("short_arena", "bounds or alignment"),
        ("misaligned", "bounds or alignment"),
        ("wrong_extent", "inconsistent dense extent"),
    ],
)
def test_bad_declaration(emitted, fault, error):
    folder, _, _, _ = emitted
    graph, _, _ = router(3)
    layout = json.loads((folder / "layout.json").read_text())
    linear, routes = graph["block_types"]["block"]["body"]["ops"]
    if fault == "missing_contract":
        del graph["required_numerical_contracts"][routes["op"]]
    elif fault == "missing_producer":
        routes["graph_slots"]["inputs"]["logits"] = "indices"
    elif fault == "short_arena":
        layout["memory"]["arena"]["total_size"] = 64
    elif fault == "misaligned":
        next(b for b in layout["memory"]["activations"]["buffers"] if b["name"] == "hidden")[
            "abs_offset"
        ] += 1
    else:
        linear["params"]["call_constants"]["linear_input_stride"] += 1
    with pytest.raises(ValueError, match=error):
        validate_entry(graph, folder, layout=layout)
