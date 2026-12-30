"""Fast diagnostics must run before code generation or reference execution."""

import json
import sys

import pytest

from version.v8.scripts import audit_kernel_map_interfaces_v8 as interfaces
from version.v8.scripts import bringup_checklist_v8 as checklist


@pytest.mark.parametrize("family", ["llama", "phi3", "ministral3", "qwen2", "qwen3"])
def test_explicit_decoder_inputs(family):
    doc = checklist._load_builtin_template_doc(family)
    # The packed QKV operation still expands to three independently bound outputs.
    gaps = checklist.audit_template_explicit_edges(doc)["missing"]
    assert gaps == []
    block = doc["block_types"]["decoder"]
    edges = {node["op"]: node["graph_slots"] for node in block["body"]["ops"] + block["footer"]
             if isinstance(node, dict) and "graph_slots" in node}
    assert edges["qkv_proj"] == {"inputs": {"x": "main_stream"}}
    packed = next(node for node in block["body"]["ops"]
                  if isinstance(node, dict) and node["op"] == "qkv_proj")
    assert packed["split_outputs"] == {
        f"{axis}_proj": {"y": f"{axis}_scratch"} for axis in "qkv"
    }
    for op, source, target in (
        ("out_proj", "attn_scratch", "main_stream"),
        ("mlp_gate_up", "main_stream", "mlp_scratch"),
        ("mlp_down", "mlp_scratch", "main_stream"),
        ("logits", "main_stream", "logits"),
    ):
        assert edges[op] == {"inputs": {"x": source}, "outputs": {"y": target}}


def invoke(monkeypatch, tmp_path, *args):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected build, trace or test execution")

    report = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["checklist", *args, "--output", str(report)])
    monkeypatch.setattr(checklist, "trace", forbidden)
    monkeypatch.setattr(checklist.subprocess, "run", forbidden)
    result = checklist.main()
    return result, json.loads(report.read_text())


def test_parakeet_preflight_without_build(monkeypatch, tmp_path):
    result, report = invoke(monkeypatch, tmp_path, "preflight", "--model", "parakeet_tdt")
    assert result == 0 and report["stage"] == "preflight"
    checks = report["models"]["parakeet_tdt"]["builtin"]
    assert "generated" not in checks
    assert any(row[-1] == "audio_wav_pcm16_parse_channel_mean_fp32"
               for row in checks["arithmetic"]["resolved"])


def test_map_debt_stops_generation(monkeypatch, tmp_path):
    audit = interfaces.build_report()
    audit["counts"]["legacy_unready_maps"] += 1000
    monkeypatch.setattr(interfaces, "build_report", lambda: audit)
    result, report = invoke(monkeypatch, tmp_path, "verify", "--model", "parakeet_tdt", "--generate")
    assert result == 1 and "legacy map interface debt" in report["reason"]


def test_missing_input_stops_generation(monkeypatch, tmp_path):
    doc = checklist._load_builtin_template_doc("parakeet_tdt")
    decoder = checklist._load_builtin_template_doc("llama")["block_types"]["decoder"]
    packed = next(node for node in decoder["body"]["ops"]
                  if isinstance(node, dict) and node["op"] == "qkv_proj")
    # Preserve every split output so only the missing input triggers rejection.
    doc["block_types"]["frontend"]["header"].append(dict(packed, graph_slots={"inputs": {}}))
    monkeypatch.setattr(checklist, "_load_builtin_template_doc", lambda name: doc)
    result, report = invoke(monkeypatch, tmp_path, "verify", "--model", "parakeet_tdt", "--generate")
    assert result == 1
    assert any(site.endswith(".qkv_proj.x") for site in
               report["models"]["parakeet_tdt"]["builtin"]["circuit"]["missing_edges"])
