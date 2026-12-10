"""Exercise generated routing, compact bank slots, and separate packed scales."""

import ctypes as ct
from ctypes.util import find_library
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tests.test_v8_inkling2_iq2_xs_projection import BLOCK
from tests.test_v8_inkling2_q3_selected_expert import ggml_dot, pack_q8_0, verified
from version.v8.scripts.build_inkling2_decoder_block_v8 import bind_mixed_decoder_weights, first_decoder_block
from version.v8.scripts.build_inkling2_mini_projection_circuit import (
    bind_packed_expert_banks, routed_expert_mixture,
)
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_F32, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS,
    GGML_TYPE_IQ4_NL, GGML_TYPE_NVFP4, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K,
)
from version.v8.scripts.replay_inkling2_routed_moe import TensorInfo
from version.v8.scripts.replay_inkling2_text_loop_v8 import gguf_copy_spans, weight_entries


def test_iq3_vector_dots_are_bit_exact_on_full_range_inputs(tmp_path):
    from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags

    try:
        avx2 = checked_target_flags("avx2_fma")
    except ValueError:
        pytest.skip("AVX2/FMA unavailable")
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "probe.c"
    source.write_text(
        '#include "packed_iq3_s_dot.h"\n'
        '#include "packed_iq3_xxs_dot.h"\n'
        'float dot_s(size_t n, const void *w, const void *x) { return ck_dot_iq3_s_q8_k(n, w, x); }\n'
        'float dot_xxs(size_t n, const void *w, const void *x) { return ck_dot_iq3_xxs_q8_k(n, w, x); }\n'
    )
    libs = []
    for name, flags in (("portable", ()), ("avx2", avx2)):
        binary = tmp_path / f"{name}.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Werror", "-ffp-contract=off", *flags,
                        "-I", str(root / "include"), "-I", str(root / "src/kernels"), "-shared", "-fPIC",
                        str(source), "-o", str(binary)], check=True)
        libs.append(ct.CDLL(str(binary)))
    rng = np.random.default_rng(3941)
    for name, block_bytes in (("dot_xxs", 98), ("dot_s", 110)):
        calls = [getattr(lib, name) for lib in libs]
        for call in calls:
            call.argtypes = [ct.c_size_t, ct.c_void_p, ct.c_void_p]
            call.restype = ct.c_float
        for n in (1, 9):
            for _ in range(64):
                w = rng.integers(0, 256, (n, block_bytes), dtype=np.uint8)
                w[:, :2] = rng.uniform(-0.15, 0.15, n).astype("<f2").view("u1").reshape(n, 2)
                x = rng.integers(0, 256, (n, 292), dtype=np.uint8)
                x[:, :4] = rng.uniform(0, 0.2, n).astype("<f4").view("u1").reshape(n, 4)
                x[:, 4:260:3] = 128
                args = (n, w.ctypes.data, x.ctypes.data)
                scalar, vector = (np.float32(call(*args)).tobytes() for call in calls)
                assert scalar == vector


def build(tmp_path, rows, width, inner, gate, up, down, gate_gain, down_gain, *,
          storage, down_storage, isa="portable"):
    graph = routed_expert_mixture(rows, width, inner, 2, 2, 2, layer=0)
    ops = graph["block_types"]["block"]["body"]["ops"]
    scales = ("gate.scale", "down.scale") if down_storage == "NVFP4" else None
    node = bind_packed_expert_banks(ops[-1], storage, down_storage, scale_names=scales)
    router = ops[0]["weight_refs"]["weight"]
    weights = {router: np.zeros((2, width), dtype=np.float32)}
    specs = {router: ([2, width], "F32")}
    banks = (
        ("gate", gate, [2, inner, width], storage),
        ("up", up, [2, inner, width], storage),
        ("down", down, [2, width, inner], down_storage),
    )
    if scales:
        banks += (("gate_up_scales", gate_gain, [2], "F32"), ("down_scales", down_gain, [2], "F32"))
    for port, value, shape, dtype in banks:
        name = node["weight_refs"][port]
        weights[name] = np.ascontiguousarray(value).reshape(-1)
        specs[name] = (shape, dtype)
    return compile_checked_weight_graph(
        tmp_path, graph, weights, specs, extra_exports=("quantize_row_q8_k_ref",), target_isa=isa,
    )


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("storage,down_storage", [
    ("IQ2_XS", "NVFP4"), ("IQ2_S", "NVFP4"), ("IQ3_XXS", "NVFP4"), ("NVFP4", "NVFP4"),
    ("Q3_K", "NVFP4"), ("IQ3_S", "IQ4_NL"), ("IQ3_XXS", "IQ4_NL"),
])
def test_generated_routing_resolves_scales_by_bank_slot(tmp_path, rows, storage, down_storage):
    width, inner = 256, 64
    fp4_block = np.array([56] * 4 + [0x22] * 32, dtype=np.uint8)
    if storage == "NVFP4":
        gate = np.tile(fp4_block, 2 * inner * width // 64)
    else:
        if storage == "Q3_K":
            layout = np.dtype([("payload", "u1", 108), ("scale", "<f2")])
        elif storage == "IQ2_XS":
            layout = BLOCK
        else:
            layout = np.dtype([("scale", "<f2"), ("payload", "u1", {"IQ2_S": 80, "IQ3_XXS": 96, "IQ3_S": 108}[storage])])
        gate = np.zeros(2 * inner, dtype=layout)
        gate["scale"] = .125
    if down_storage == "IQ4_NL":
        gate["scale"][inner:] = .0625
        down = np.tile(np.array([0, 0x30] + [0xff] * 16, dtype=np.uint8), 2 * width * inner // 32)
    else:
        down = np.tile(fp4_block, 2 * width)
    scales = np.array([.125, .0625], dtype=np.float32)
    down_gain = np.array([.25, .5], dtype=np.float32)
    run, arena, view, _ = build(tmp_path, rows, width, inner,
                                gate.view(np.uint8), gate.view(np.uint8), down, scales, down_gain,
                                storage=storage, down_storage=down_storage)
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


@pytest.mark.parametrize("storage,gate_type,down_type", [
    ("IQ2_XS", GGML_TYPE_IQ2_XS, GGML_TYPE_NVFP4), ("IQ2_S", GGML_TYPE_IQ2_S, GGML_TYPE_NVFP4),
    ("IQ3_XXS", GGML_TYPE_IQ3_XXS, GGML_TYPE_NVFP4), ("NVFP4", GGML_TYPE_NVFP4, GGML_TYPE_NVFP4),
    ("Q3_K", GGML_TYPE_Q3_K, GGML_TYPE_NVFP4),
    ("IQ3_S", GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL), ("IQ3_XXS", GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL),
])
def test_mixed_decoder_binds_only_the_declared_scale_contract(storage, gate_type, down_type):
    def graph():
        return first_decoder_block(prefill_tokens=2, width=256, kv_heads=1, query_heads=2, dim=128,
                                   relative_dim=2, band=3, window=4, inner=64, experts=2, top_k=2, slots=2)

    types = {"blk.0." + name + ".weight": GGML_TYPE_Q4_K for name in (
        "attn_q", "attn_k", "attn_v", "attn_rel", "attn_sink_proj", "attn_gate", "attn_output",
    )}
    types["blk.0.ffn_gate_up_exps.weight"] = gate_type
    types["blk.0.ffn_down_exps.weight"] = down_type
    names = ["blk.0.ffn_gate_up_exps.scale", "blk.0.ffn_down_exps.scale"]
    if down_type == GGML_TYPE_IQ4_NL:
        with pytest.raises(ValueError, match="does not consume external scales"):
            bind_mixed_decoder_weights(graph(), {**types, names[0]: GGML_TYPE_F32})
        generated = bind_mixed_decoder_weights(graph(), types)
        entries = {entry["name"] for entry in weight_entries(generated)}
        assert not entries.intersection(names)
        assert sum(op["kernel"] == f"routed_softcapped_experts_checked_{storage.lower()}_iq4_nl"
                   for op in generated["block_types"]["block"]["body"]["ops"]) == 2
        return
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


@pytest.mark.parametrize("storage,down_storage,variable,block,block_bytes,digest", [
    ("IQ2_XS", "NVFP4", "CK_INKLING_SCALED_EXPERTS", 256, 74, "7f3ebddafeefb2a76fda778b627798451e5ac8d48e647da865444cec967f5742"),
    ("IQ2_S", "NVFP4", "CK_INKLING_SCALED_IQ2_S_EXPERTS", 256, 82, "2ba9061e18fba67b1926bd152c3abd52f4b4d94b49b1bd9c939d1951db824a9a"),
    ("IQ3_XXS", "NVFP4", "CK_INKLING_SCALED_IQ3_XXS_EXPERTS", 256, 98, "fae5a6e5f6ed053ac9962c07965632a5c9171af5b4170fa2eae9d6a6cfb757d1"),
    ("NVFP4", "NVFP4", "CK_INKLING_SCALED_NVFP4_EXPERTS", 64, 36, "d3c7d5c1c109d727016100c9cc6ba01665a0467f21b31b525cca2541373305d0"),
    ("Q3_K", "NVFP4", "CK_INKLING_SCALED_Q3_K_EXPERTS", 256, 110, "9b42b85608014bd65b887364a2dc97ab30a454466958a226aadd47331d80542d"),
    ("IQ3_S", "IQ4_NL", "CK_INKLING_IQ3_S_EXPERTS", 256, 110, "8d38e1dee502d977ba708ed12a4e3d3abb54305ae03c963d3605118495a869ea"),
    ("IQ3_XXS", "IQ4_NL", "CK_INKLING_IQ3_XXS_IQ4_EXPERTS", 256, 98, "fb6d90be914278308ef8ed27495afa079ae5882132f78b5f8790ff6a8dfb5be4"),
])
@pytest.mark.parametrize("isa", ["portable", "avx2_fma"])
def test_released_banks_and_stored_scales_match_separate_ggml_dots(
    tmp_path, storage, down_storage, variable, block, block_bytes, digest, isa,
):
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
    down_block, down_block_bytes = (64, 36) if down_storage == "NVFP4" else (32, 18)
    down_row = inner // down_block * down_block_bytes
    matrix_end = gate_bytes + 2 * width * down_row
    if down_storage == "NVFP4":
        combined, down, g, d = np.split(raw, [gate_bytes, matrix_end, matrix_end + 8])
        g, d = g.view("<f4"), d.view("<f4")
    else:
        assert raw.size == matrix_end
        combined, down = np.split(raw, [gate_bytes])
        g = d = np.ones(2, dtype=np.float32)
    gate, up = np.split(combined.reshape(2, -1), 2, axis=1)
    down = down.reshape(2, -1)
    run, arena, view, cke = build(tmp_path, rows, width, inner, gate, up, down, g, d,
                                  storage=storage, down_storage=down_storage, isa=isa)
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
        oracle_gate = "q3_K" if storage == "Q3_K" else storage.lower()
        dot = getattr(cpu, f"ggml_vec_dot_{oracle_gate}_q8_K_generic")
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
        down_dot = cpu.ggml_vec_dot_nvfp4_q8_0 if down_storage == "NVFP4" else cpu.ggml_vec_dot_iq4_nl_q8_0_generic
        results.append(ggml_dot(down_dot, inner, down_row,
                                down[slot], pack_q8_0(activation)) * d[slot])
    expected = np.stack(results, axis=1).reshape(rows * 2, width)
    print(storage, down_storage, isa, "released route max abs:", float(np.max(np.abs(view("expert_output") - expected))))
    np.testing.assert_allclose(view("expert_output"), expected, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(view("mixture"), (results[0] + results[1]) * 4, atol=8e-5, rtol=2e-5)
