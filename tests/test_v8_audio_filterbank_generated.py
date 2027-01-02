"""Replay two adjacent native filterbank operations through the checked compiler."""
import ctypes
import json
from pathlib import Path

import numpy as np
import pytest

from tests.v8_checked_graph_test_support import compile_native_graph


def test_project_overlap(tmp_path):
    sizes = {"samples": 3, "basis": 6, "tail": 2, "head": 2, "result": 2}
    project = {
        "id": "project", "op": "audio_filterbank_project",
        "kernel": "audio_filterbank_project_f32", "returns_status": True,
        "params": {"bins": 3, "rows": 2, "call_constants": {"audio_filterbank_project_bins": 3,
                                      "audio_filterbank_project_coefficients": 6,
                                      "audio_filterbank_project_rows": 2}},
        "graph_slots": {"inputs": {"samples": "external:samples", "basis": "external:basis"},
                        "outputs": {"output": "head"}},
    }
    overlap = {
        "id": "overlap", "op": "audio_overlap_add",
        "kernel": "audio_overlap_add_f32", "returns_status": True,
        "params": {"count": 2, "call_constants": {"audio_overlap_add_count": 2}},
        "graph_slots": {"inputs": {"tail": "external:tail", "head": "head"},
                        "outputs": {"output": "result"}},
    }
    circuit = {
        "version": 3, "name": "synthetic_audio_filterbank", "family": "bounded_graph",
        "checked_native_entry": True, "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {key: {"shape": [size]} for key, size in sizes.items()},
        "activation_bindings": {key: key for key in sizes},
        "native_entry": {"function": "ck_test_filterbank",
                         "params": [{"c_type": "uint8_t *", "name": "arena"},
                                    {"c_type": "size_t", "name": "arena_bytes"}],
                         "arena": {"pointer": "arena", "bytes": "arena_bytes"}},
        "sequence": ["component"], "block_types": {"component": {
            "sequence": ["header", "body", "footer"], "header": [project],
            "body": {"type": "dense", "ops": [overlap]}, "footer": []}},
    }
    contract = Path(__file__).resolve().parents[1] / "version/v8/contracts/mp3_pcm16.json"
    declarations = json.loads(contract.read_text())["required_numerical_contracts"]
    circuit["required_numerical_contracts"] = {
        node["op"]: declarations[node["op"]] for node in (project, overlap)
    }
    path = tmp_path / "circuit.json"
    path.write_text(json.dumps(circuit))
    source = {"config": {"model": circuit["name"], "arch": circuit["name"],
                         "num_layers": 1, "embed_dim": 3, "num_heads": 1,
                         "num_kv_heads": 1, "head_dim": 3, "intermediate_size": 3,
                         "context_length": 1, "max_seq_len": 1, "vocab_size": 1},
              "entries": [], "quant_summary": {}, "template": circuit}
    layout, calls, library, loaded, function = compile_native_graph(tmp_path, source, path)
    assert not calls["errors"]
    assert [op["function"] for op in calls["operations"]] == [project["kernel"], overlap["kernel"]]
    size = layout["memory"]["arena"]["total_size"]
    raw = (ctypes.c_uint8 * (size + 63))()
    arena = (ctypes.c_uint8 * size).from_buffer(raw, (-ctypes.addressof(raw)) & 63)
    function.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    buffers = {e["name"]: np.ndarray(sizes[e["name"]], np.float32, buffer=arena, offset=e["abs_offset"])
               for e in layout["memory"]["activations"]["buffers"] if e["name"] in sizes}
    buffers["samples"][:] = [1, 2, -3]
    buffers["basis"][:] = [1, 0, 1, 0, 2, 1]
    buffers["tail"][:] = [4, -5]
    assert function(arena, size) == 0
    np.testing.assert_array_equal(buffers["result"], [2, -4])

    project["params"]["call_constants"]["audio_filterbank_project_coefficients"] = 5
    path.write_text(json.dumps(circuit))
    with pytest.raises(RuntimeError, match="basis span exceeds claimed capacity"):
        compile_native_graph(tmp_path, source, path)
