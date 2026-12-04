"""Exercise generated routing, compact bank slots, and separate packed scales."""

import ctypes as ct
from ctypes.util import find_library
import os

import numpy as np
import pytest

from tests.test_v8_inkling2_iq2_xs_projection import BLOCK
from tests.test_v8_inkling2_q3_selected_expert import ggml_dot, pack_q8_0, verified
from version.v8.scripts.build_inkling2_decoder_block_v8 import bind_mixed_decoder_weights, first_decoder_block
from version.v8.scripts.build_inkling2_mini_projection_circuit import (
    bind_scaled_nvfp4_expert_banks, routed_expert_mixture,
)
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_F32, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_NVFP4, GGML_TYPE_Q4_K,
)
from version.v8.scripts.replay_inkling2_routed_moe import TensorInfo
from version.v8.scripts.replay_inkling2_text_loop_v8 import gguf_copy_spans, weight_entries


def build(tmp_path, rows, width, inner, gate, up, down, gate_gain, down_gain, *, storage, isa="portable"):
    graph = routed_expert_mixture(rows, width, inner, 2, 2, 2, layer=0)
    ops = graph["block_types"]["block"]["body"]["ops"]
    node = bind_scaled_nvfp4_expert_banks(ops[-1], "gate.scale", "down.scale", gate_storage=storage)
    router = ops[0]["weight_refs"]["weight"]
    weights = {router: np.zeros((2, width), dtype=np.float32)}
    specs = {router: ([2, width], "F32")}
    for port, value, shape, dtype in (
        ("gate", gate, [2, inner, width], storage),
        ("up", up, [2, inner, width], storage),
        ("down", down, [2, width, inner], "NVFP4"),
        ("gate_up_scales", gate_gain, [2], "F32"),
        ("down_scales", down_gain, [2], "F32"),
    ):
        name = node["weight_refs"][port]
        weights[name] = np.ascontiguousarray(value).reshape(-1)
        specs[name] = (shape, dtype)
    return compile_checked_weight_graph(
        tmp_path, graph, weights, specs, extra_exports=("quantize_row_q8_k_ref",), target_isa=isa,
    )


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("storage", ["IQ2_XS", "IQ2_S", "IQ3_XXS", "NVFP4"])
def test_generated_routing_resolves_scales_by_bank_slot(tmp_path, rows, storage):
    width, inner = 256, 64
    fp4_block = np.array([56] * 4 + [0x22] * 32, dtype=np.uint8)
    if storage == "NVFP4":
        gate = np.tile(fp4_block, 2 * inner * width // 64)
    else:
        layout = BLOCK if storage == "IQ2_XS" else np.dtype([
            ("scale", "<f2"), ("payload", "u1", {"IQ2_S": 80, "IQ3_XXS": 96}[storage]),
        ])
        gate = np.zeros(2 * inner, dtype=layout)
        gate["scale"] = .125
    down = np.tile(fp4_block, 2 * width)
    scales = np.array([.125, .0625], dtype=np.float32)
    down_gain = np.array([.25, .5], dtype=np.float32)
    run, arena, view, _ = build(tmp_path, rows, width, inner,
                                gate.view(np.uint8), gate.view(np.uint8), down, scales, down_gain, storage=storage)
    view("hidden")[:] = 0
    view("hidden")[:, 0] = [127, -127][:rows]
    view("correction_bias")[:] = [-1, 1]
    view("expert_slots", np.int32)[:] = [1, 0]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("indices", np.int32), np.tile([1, 0], (rows, 1)))
    np.testing.assert_array_equal(view("route_weights"), np.full((rows, 2), 4, dtype=np.float32))
    routed = view("expert_output").copy().reshape(rows, 2, width)
    assert np.all(routed[0] > 0)
    assert not np.array_equal(routed[:, 0], routed[:, 1])
    np.testing.assert_array_equal(view("mixture"), routed[:, 0] * 4 + routed[:, 1] * 4)
    view("expert_slots", np.int32)[:] = [0, 1]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("expert_output").reshape(rows, 2, width), routed[:, ::-1])
    prior = view("mixture").copy()
    view("expert_slots", np.int32)[0] = -1
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("mixture"), prior)


@pytest.mark.parametrize("storage,gate_type", [
    ("IQ2_XS", GGML_TYPE_IQ2_XS), ("IQ2_S", GGML_TYPE_IQ2_S),
    ("IQ3_XXS", GGML_TYPE_IQ3_XXS), ("NVFP4", GGML_TYPE_NVFP4),
])
def test_mixed_decoder_requires_stored_scales_in_both_phases(storage, gate_type):
    def graph():
        return first_decoder_block(prefill_tokens=2, width=256, kv_heads=1, query_heads=2, dim=128,
                                   relative_dim=2, band=3, window=4, inner=64, experts=2, top_k=2, slots=2)

    types = {"blk.0." + name + ".weight": GGML_TYPE_Q4_K for name in (
        "attn_q", "attn_k", "attn_v", "attn_rel", "attn_sink_proj", "attn_gate", "attn_output",
    )}
    types["blk.0.ffn_gate_up_exps.weight"] = gate_type
    types["blk.0.ffn_down_exps.weight"] = GGML_TYPE_NVFP4
    names = ["blk.0.ffn_gate_up_exps.scale", "blk.0.ffn_down_exps.scale"]
    with pytest.raises(ValueError, match="both FP32 scale vectors"):
        bind_mixed_decoder_weights(graph(), {**types, names[0]: GGML_TYPE_F32})
    generated = bind_mixed_decoder_weights(graph(), {**types, **dict.fromkeys(names, GGML_TYPE_F32)})
    ops = generated["block_types"]["block"]["body"]["ops"]
    mixes = [op for op in ops if op["kernel"] == f"routed_softcapped_experts_checked_{storage.lower()}_nvfp4_scaled"]
    assert len(mixes) == 2
    assert all(list(op["weight_refs"].values())[-2:] == names for op in mixes)
    entries = {entry["name"]: entry for entry in weight_entries(generated)}
    for name in names:
        tensors = {name: TensorInfo(name, (2,), GGML_TYPE_F32, 32)}
        assert list(gguf_copy_spans(tensors, 1024, entries[name], {})) == [(1056, 0, 8)]


@pytest.mark.parametrize("storage,variable,block,block_bytes,digest", [
    ("IQ2_XS", "CK_INKLING_SCALED_EXPERTS", 256, 74, "7f3ebddafeefb2a76fda778b627798451e5ac8d48e647da865444cec967f5742"),
    ("IQ2_S", "CK_INKLING_SCALED_IQ2_S_EXPERTS", 256, 82, "2ba9061e18fba67b1926bd152c3abd52f4b4d94b49b1bd9c939d1951db824a9a"),
    ("IQ3_XXS", "CK_INKLING_SCALED_IQ3_XXS_EXPERTS", 256, 98, "fae5a6e5f6ed053ac9962c07965632a5c9171af5b4170fa2eae9d6a6cfb757d1"),
    ("NVFP4", "CK_INKLING_SCALED_NVFP4_EXPERTS", 64, 36, "d3c7d5c1c109d727016100c9cc6ba01665a0467f21b31b525cca2541373305d0"),
])
@pytest.mark.parametrize("isa", ["portable", "avx2_fma"])
def test_released_banks_and_stored_scales_match_separate_ggml_dots(tmp_path, storage, variable, block, block_bytes, digest, isa):
    from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags

    fixture = os.environ.get(variable)
    library = os.environ.get("CK_LLAMA_GGML_CPU_LIB")
    if not fixture or not library:
        pytest.skip("released expert banks and GGML CPU library not configured")
    try:
        checked_target_flags(isa)
    except ValueError:
        pytest.skip(f"{isa} unavailable")
    raw = verified(fixture, digest)
    rows, width, inner = 2, 2304, 1152
    gate_row = width // block * block_bytes
    gate_bytes = 4 * inner * gate_row
    matrix_end = gate_bytes + 2 * width * (inner // 64) * 36
    combined, down, g, d = np.split(raw, [gate_bytes, matrix_end, matrix_end + 8])
    gate, up = np.split(combined.reshape(2, -1), 2, axis=1)
    down = down.reshape(2, -1)
    g, d = g.view("<f4"), d.view("<f4")
    run, arena, view, cke = build(tmp_path, rows, width, inner, gate, up, down, g, d, storage=storage, isa=isa)
    x = np.random.default_rng(811).normal(0, .25, (rows, width)).astype(np.float32)
    view("hidden")[:] = x
    view("correction_bias")[:] = [-1, 1]
    view("expert_slots", np.int32)[:] = [1, 0]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("indices", np.int32), [[1, 0], [1, 0]])

    cpu = ct.CDLL(library)
    cpu.ggml_cpu_init()
    if storage == "NVFP4":
        dot = cpu.ggml_vec_dot_nvfp4_q8_0
        packed = pack_q8_0(x)
    else:
        dot = getattr(cpu, f"ggml_vec_dot_{storage.lower()}_q8_K_generic")
        quant = cke.quantize_row_q8_k_ref
        quant.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
        quant.restype = None
        packed = np.empty((rows, width // 256 * 292), dtype=np.uint8)
        for row in range(rows):
            quant(x[row].ctypes.data, packed[row].ctypes.data, width)
    results = []
    # Use scalar libm at the declared activation boundary. NumPy's vector
    # tanh/exp and division reassociation can cross a Q8_0 rounding midpoint.
    libm = ct.CDLL(find_library("m"))
    for f in (libm.tanhf, libm.expf):
        f.argtypes = [ct.c_float]
        f.restype = ct.c_float

    def elementwise(f, x):
        return np.fromiter(map(f, x.ravel()), dtype=np.float32, count=x.size).reshape(x.shape)

    for slot in range(2):
        fused = np.concatenate((gate[slot], up[slot]))
        gate_out, up_out = np.split(ggml_dot(dot, width, gate_row, fused, packed) * g[slot], 2, axis=1)
        capped_gate = 4 * elementwise(libm.tanhf, gate_out * np.float32(.25))
        capped_up = 25 * elementwise(libm.tanhf, up_out * np.float32(.04))
        activation = (capped_gate * (1 / (1 + elementwise(libm.expf, -gate_out)))) * capped_up
        results.append(ggml_dot(cpu.ggml_vec_dot_nvfp4_q8_0, inner, inner // 64 * 36,
                                down[slot], pack_q8_0(activation)) * d[slot])
    expected = np.stack(results, axis=1).reshape(rows * 2, width)
    print(storage, isa, "released route max abs:", float(np.max(np.abs(view("expert_output") - expected))))
    np.testing.assert_allclose(view("expert_output"), expected, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(view("mixture"), (results[0] + results[1]) * 4, atol=8e-5, rtol=2e-5)
