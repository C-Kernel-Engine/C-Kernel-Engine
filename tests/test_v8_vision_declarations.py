"""Contracts for map-driven image graphs. The grid suites run the resulting C."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from version.v8.scripts import checked_vision_circuit_v8 as vision
from version.v8.scripts.build_clip_hd_v8 import single_crop
from version.v8.scripts.build_pixtral_encoder_v8 import patch_encoder


@pytest.mark.parametrize("build,args,digest", [
    (patch_encoder, (56, 56, 14, 1024, 16, 4096, 24, 3072, 2, 1e-5),
     "0bfba868520d67e1ae6470fa6ddf7684f13f4bcdff8f0c9500d5215d2a75bc7a"),
    (single_crop, (), "d986603dc00e9acbd274d224f820c2d1542e9ac469fa8226e2c4efb6307ae3e8"),
])
def test_published_graph_and_weight_order(build, args, digest):
    # The shared contract in #1703 names the no-bias op linear_rows_no_bias_scalar_fp64.
    # Verified against ae2ecc54a. Only op labels changed (172 Pixtral and one Phi).
    # Phi baseline from 1fc9dd17f. Pixtral changes only the 50 RMSNorm providers
    # to accumulate FP32 squares in FP64. Include weight inventory order,
    # shapes, call constants, graph edges, execution exports and provider IDs.
    graph = build(*args)
    data = json.dumps([graph.circuit, list(graph.weights.items())], sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(data.encode()).hexdigest() == digest


def test_declared_layers_and_panel_selection():
    graph = single_crop(12, 2, 24, 3, 64, 3, 17)
    nodes = {node["id"]: node for node in graph.ops}
    assert nodes["layer2_attn_norm"]["graph_slots"]["inputs"] == {"input": "layer1_sum"}
    assert nodes["spatial"]["graph_slots"]["inputs"] == {"input": "layer2_sum"}
    assert nodes["layer1_fc1"]["kernel"] == "linear_rows_panel32_checked_f32"
    assert graph.weights["v.blk.1.ffn_down.weight"] == ([2, 2, 24, 16], "F32")
    assert nodes["layer1_fc2"]["kernel"] == "linear_rows_checked_f32"
    assert graph.weights["v.blk.1.ffn_up.weight"] == ([24, 64], "F32")
    assert nodes["layer1_fc2"]["params"]["call_constants"]["linear_input_stride"] == 64


@pytest.fixture
def declaration(tmp_path, monkeypatch):
    source = vision.CIRCUITS / "pixtral.json"
    doc = json.loads(source.read_text())
    monkeypatch.setattr(vision, "CIRCUITS", tmp_path)

    def bind():
        (tmp_path / source.name).write_text(json.dumps(doc))
        return patch_encoder(8, 12, 2, 16, 2, 24, 2, 12, 2, 1e-5)

    return doc, bind


def test_editing_declaration_changes_edges_and_weights(declaration):
    doc, bind = declaration
    attention = next(node for node in doc["body"] if node["id"].endswith("_context"))
    attention["inputs"]["query"] = "block{i}_q"
    doc["footer"][0]["weights"]["gamma"] = "alternate.weight"
    graph = bind()
    nodes = {node["id"]: node for node in graph.ops}
    assert nodes["block1_context"]["graph_slots"]["inputs"]["query"] == "block1_q"
    assert "alternate.weight" in graph.weights and "mm.input_norm.weight" not in graph.weights


@pytest.mark.parametrize("mutate,reason", [
    (lambda d: d.update(carry="pre"), "carry"),
    (lambda d: d["header"][0].update(kernel="../unregistered"), "kernel ID"),
    (lambda d: d["header"][0]["inputs"].update(input="future"), "incompatible input"),
    (lambda d: d["header"][0]["weights"].pop("bias"), "weights disagree"),
    (lambda d: d["header"][0].update(constants={"linear_rows": 1}), "conflicting ABI"),
    (lambda d: d["footer"][-1].update(view=[1, 1]), "invalid output view"),
    (lambda d: d["body"][0]["params"].update(R="unknown"), "unknown dimension"),
])
def test_malformed_circuit_fails_before_compilation(declaration, mutate, reason):
    doc, bind = declaration
    mutate(doc)
    with pytest.raises(ValueError, match=reason):
        bind()


def test_inspection_resolves_the_tracked_declaration():
    script = vision.V8 / "scripts/export_diagnostic_circuit_v8.py"
    for name in ("pixtral", "clip_hd"):
        path = subprocess.check_output([sys.executable, script, "--name", f"vision/{name}"], text=True)
        assert Path(path.strip()) == vision.CIRCUITS / f"{name}.json"
