"""Generated AVX2 panel projection must preserve the ordered reference bits."""

import numpy as np
import pytest

from tests.test_v8_sam_connected_attention import bits
from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags
from version.v8.scripts.checked_circuit_authoring_v8 import select_ordered_bf16_avx2_panel
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.sam_attention_circuit_v8 import _projection


def test_generated_avx2_panel_matches_reference_tile_tail_and_rejection(tmp_path, monkeypatch):
    try:
        checked_target_flags("avx2_fma")
    except ValueError as e:
        pytest.skip(str(e))
    monkeypatch.setenv("CK_NUM_THREADS","2")
    monkeypatch.setenv("CK_THREADPOOL_CAPACITY","2")
    m,k,n = 5,9,65
    op = _projection("external:input","output",m,k,n,"projection")
    graph = {
        "version": 3, "name": "bf16_panel_probe", "family": "bounded_graph",
        "checked_native_entry": True,
        "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {"input": {"shape": [m,k]}, "output": {"shape": [m,n]}},
        "activation_bindings": {"input": "input", "output": "output"},
        "native_entry": {
            "function": "ck_panel_probe",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["block"],
        "block_types": {"block": {"sequence": ["header", "body", "footer"], "header": [],
                                  "body": {"type": "dense", "ops": []}, "footer": []}},
    }
    rng = np.random.default_rng(1345)
    x, w, b = [rng.integers(-16,17,shape).astype(np.float32)/16
               for shape in ((m,k),(n,k),(n,))]
    x[0,:3] = (2.0**55,1,-(2.0**55))
    w[:,:3] = 1
    weights = {"projection.weight": bits(w), "projection.bias": bits(b)}
    declarations = {name: (list(value.shape),"BF16") for name,value in weights.items()}
    config = {"num_layers": 1, "embed_dim": k, "head_dim": k, "intermediate_size": n,
              "num_heads": 1, "num_kv_heads": 1, "context_length": m, "max_seq_len": m,
              "activation_buffer_dtypes": {"input": "bf16", "output": "bf16"}}

    def build(name, selected, target):
        folder = tmp_path/name
        folder.mkdir()
        graph["block_types"]["block"]["body"]["ops"] = [selected]
        fn, arena, view, _ = compile_checked_weight_graph(folder,graph,weights,declarations,
                                    source_config=config,target_isa=target)
        view("input",np.uint16)[:] = bits(x)
        assert fn(arena,len(arena)) == 0
        return fn, arena, view

    _,_,reference = build("reference",op,"portable")
    fn,arena,view = build("panel",select_ordered_bf16_avx2_panel(op),"avx2_fma")
    expected = reference("output",np.uint16)
    np.testing.assert_array_equal(view("output",np.uint16),expected)
    view("input",np.uint16)[-1,-1] = 0x7f80
    assert fn(arena,len(arena)) != 0
    np.testing.assert_array_equal(view("output",np.uint16),expected)

    # Finite operands can still overflow at the output store, after earlier rows succeeded.
    input_view = view("input", np.uint16)
    input_view[:] = bits(x)
    input_view[-1, :2] = 0x7f7f
    assert fn(arena, len(arena)) == -3
    np.testing.assert_array_equal(view("output", np.uint16), expected)
    input_view[:] = bits(x)
    assert fn(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output", np.uint16), expected)
