import ctypes
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.build_inkling2_decoder_block_v8 import first_block_weights
from version.v8.scripts.build_inkling2_text_loop_v8 import resident_text_loop
from version.v8.scripts.convert_gguf_to_bump_v8 import GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph
from tests.test_v8_inkling2_text_loop import CONFIG


def build(tmp_path, table, weight, width, *, isa="portable", export_pack=False):
    rows, vocab, channels = 2, 4, 4
    graph = projection_graph(rows, width, channels)
    graph["activation_buffers"]["ids"] = {"shape": [rows]}
    graph["activation_bindings"]["ids"] = "ids"
    ops = graph["block_types"]["block"]["body"]["ops"]
    projection = ops[0]
    projection.update(op="linear_rows_checked_no_bias", kernel="linear_rows_q5_k_q8_k_checked_f32")
    projection["graph_slots"]["inputs"]["input"] = "input"
    projection["params"].update(W=rows * (channels + width // 256 * 73))
    projection["params"]["call_constants"] = {
        "rows": rows, "width": width, "channels": channels, "weight_bytes": weight.nbytes,
        "input_elements": rows * width, "output_elements": rows * channels,
        "work_elements": projection["params"]["W"],
    }
    ops.insert(0, {
        "id": "lookup", "op": "embedding_lookup_q5_k_checked",
        "kernel": "embedding_lookup_q5_k_checked_f32", "returns_status": True,
        "weight_refs": {"table": "embedding.weight"},
        "graph_slots": {"inputs": {"ids": "external:ids"}, "outputs": {"output": "input"}},
        "params": {"T": rows, "V": vocab, "C": width, "call_constants": {
            "ids_elements": rows, "table_bytes": table.nbytes, "output_elements": rows * width,
            "tokens": rows, "vocabulary": vocab, "width": width,
        }},
    })
    return compile_checked_weight_graph(
        tmp_path, graph, {"embedding.weight": table, "projection.weight": weight},
        {"embedding.weight": ([vocab, width], "Q5_K"), "projection.weight": ([channels, width], "Q5_K")},
        source_config={"model": "packed_token_io", "arch": "bounded_graph", "num_layers": 1,
                       "embed_dim": width, "num_heads": 1, "num_kv_heads": 1, "head_dim": width,
                       "intermediate_size": width, "context_length": rows, "max_seq_len": rows,
                       "vocab_size": vocab},
        target_isa=isa, extra_exports=("quantize_row_q8_k_ref",) if export_pack else (),
    )


def synthetic_blocks():
    packed = np.zeros((4, 176), dtype=np.uint8)
    packed[:, :4] = np.array([0.125, 0.25], dtype="<f2").view(np.uint8)
    packed[:, 4:12] = 1
    packed[:, 12:16] = 0x11
    packed[:, 48:] = np.array([0x33, 0x11, 0x22, 0x44], dtype=np.uint8)[:, None]
    packed[3, 16:48] = 255
    return packed.ravel()


def test_generated_q5_k_token_io_and_invalid_id(tmp_path):
    packed = synthetic_blocks()
    fn, arena, view, _ = build(tmp_path, packed, packed, 256)
    view("ids", np.int32)[:] = [3, 1]
    assert fn(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("input"), np.broadcast_to([[2.25], [-0.125]], (2, 256)))
    expected = np.array([[2.25], [-0.125]]) * np.array([0.125, -0.125, 0, 2.25]) * 256
    np.testing.assert_allclose(view("output"), expected, atol=2e-4, rtol=0)
    view("input")[:] = 19
    view("output")[:] = 42
    view("ids", np.int32)[1] = 4
    assert fn(arena, len(arena)) != 0
    assert np.all(view("input") == 19)
    assert np.all(view("output") == 42)


def test_resident_circuit_binds_q5_k_in_both_phases():
    config = {**CONFIG, "hidden_size": 256, "head_dim": 128, "swa_head_dim": 128}
    types = {"token_embd.weight": GGML_TYPE_Q5_K, "output.weight": GGML_TYPE_Q5_K}
    for name, (_, dtype) in first_block_weights(resident_text_loop(config, 2, 8)).items():
        if name.endswith("expert_bank.gate"):
            types[name.replace("expert_bank.gate", "ffn_gate_up_exps.weight")] = GGML_TYPE_Q4_K
        elif name.endswith("expert_bank.down"):
            types[name.replace("expert_bank.down", "ffn_down_exps.weight")] = GGML_TYPE_Q8_0
        elif dtype == "Q8_0" and not name.endswith("expert_bank.up"):
            types.setdefault(name, GGML_TYPE_Q4_K)
    graph = resident_text_loop(config, 2, 8, tensor_types=types)
    specs = first_block_weights(graph)
    for name, kernel in (
        ("token_embd.weight", "embedding_lookup_q5_k_checked_f32"),
        ("output.weight", "linear_rows_q5_k_q8_k_checked_f32"),
    ):
        assert specs[name][1] == "Q5_K"
        ops = graph["block_types"]["block"]["body"]["ops"]
        assert [op["kernel"] for op in ops if name in op.get("weight_refs", {}).values()] == [kernel, kernel]


@pytest.mark.parametrize("isa", ["portable", "avx2_fma"])
def test_released_inkling_q5_k_rows_match_ggml(tmp_path, isa):
    artifact = os.environ.get("CK_INKLING_Q5_ROWS_PREFIX")
    ggml = os.environ.get("CK_INKLING_Q5_GGML_LIBDIR")
    if not artifact or not ggml:
        pytest.skip("released Q5_K row slices and GGML library directory not configured")
    if isa == "avx2_fma" and not {"avx2", "fma"} <= set(Path("/proc/cpuinfo").read_text().split()):
        pytest.skip("requires AVX2 and FMA")
    width = 2304
    stride = 1584
    weights = []
    for name, digest in (
        ("token_embd", "da8bc53ea1a21ad5a01218a09ceedc93824d26f6bdc1058b55b219792cacb5f5"),
        ("output", "13be560997462a41f8542106aa16642ddcce25913c086b74d62c7cc80a6e8618"),
    ):
        data = Path(f"{artifact}-{name}.weight-rows-1024.bin").read_bytes()
        assert len(data) == 4 * stride and hashlib.sha256(data).hexdigest() == digest
        weights.append(np.frombuffer(data, dtype=np.uint8))
    fn, arena, view, cke = build(tmp_path, *weights, width, isa=isa, export_pack=True)
    view("ids", np.int32)[:] = [3, 1]
    assert fn(arena, len(arena)) == 0
    base = ctypes.CDLL(str(Path(ggml) / "libggml-base.so"))
    cpu = ctypes.CDLL(str(Path(ggml) / "libggml-cpu.so"))
    cpu.ggml_cpu_init()
    ptr = ctypes.c_void_p
    dequant = base.dequantize_row_q5_K
    dequant.argtypes = [ptr, ptr, ctypes.c_int64]
    dequant.restype = None
    pack = cke.quantize_row_q8_k_ref
    pack.argtypes = [ptr, ptr, ctypes.c_int]
    pack.restype = None
    dot = cpu.ggml_vec_dot_q5_K_q8_K_generic
    dot.argtypes = [ctypes.c_int, ptr, ctypes.c_size_t, ptr, ctypes.c_size_t, ptr,
                    ctypes.c_size_t, ctypes.c_int]
    dot.restype = None
    for row, token in enumerate([3, 1]):
        expected = np.empty(width, dtype=np.float32)
        dequant(weights[0].ctypes.data + token * stride, expected.ctypes.data, width)
        np.testing.assert_array_equal(view("input")[row], expected)
        activation = np.empty(width // 256 * 292, dtype=np.uint8)
        pack(expected.ctypes.data, activation.ctypes.data, width)
        logits = np.empty(4, dtype=np.float32)
        for col in range(4):
            dot(width, logits.ctypes.data + 4 * col, 0, weights[1].ctypes.data + col * stride, 0,
                activation.ctypes.data, 0, 1)
        np.testing.assert_allclose(view("output")[row], logits, atol=2e-6, rtol=2e-6)
