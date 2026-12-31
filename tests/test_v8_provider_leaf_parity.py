"""Direct numerical checks for providers previously covered through larger graphs."""

import ctypes as ct
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
SIZE = ct.c_size_t


@pytest.fixture(scope="module")
def engine():
    return ct.CDLL(str(ROOT / "build/libckernel_engine.so"))


@pytest.mark.parametrize("symbol", [
    "rmsnorm_rows_checked_f32",
    "rmsnorm_f32_square_f64_sum_rows_checked",
])
def test_rms_reduction(engine, symbol):
    run = getattr(engine, symbol)
    run.argtypes = [F32, SIZE, SIZE, F32, SIZE, F32, SIZE, SIZE, SIZE, SIZE, ct.c_float]
    width = 65
    x = np.ones((3, width + 2), dtype="f4")
    x[0, 0] = 8192  # FP32 accumulation loses subsequent unit squares.
    x[1] = 0
    x[2] = np.arange(x.shape[1]) - 32
    gamma = np.linspace(-2, 2, width, dtype="f4")
    y = np.full((3, width + 3), -91, dtype="f4")

    def invoke():
        return run(x, x.size, x.shape[1], gamma, width, y, y.size, y.shape[1], 3, width, 1e-6)

    assert invoke() == 0
    values = x[:, :width]
    squares = values**2
    narrow = np.add.accumulate(squares, axis=1)[:, -1] / np.float32(width)
    wide = squares.mean(axis=1, dtype="f8").astype("f4")
    assert narrow[0] != wide[0]
    mean = narrow if symbol == "rmsnorm_rows_checked_f32" else wide
    scale = np.float32(1) / np.sqrt(mean + np.float32(1e-6))
    np.testing.assert_array_equal(y[:, :width], values * scale[:, None] * gamma)
    np.testing.assert_array_equal(y[:, width:], -91)
    before = y.copy()
    x[0, 0], x[-1, width - 1] = 1, np.nan
    assert invoke() != 0
    np.testing.assert_array_equal(y, before)


def test_factored_rope(engine):
    run = engine.rope_precompute_cache_factored
    run.argtypes = [F32, F32, ct.c_int, ct.c_int, ct.c_float, ct.c_int, ct.c_char_p, ct.c_float, F32]
    run.restype = None
    factors = np.array([1, 2, 0.5, 3], dtype="f4")
    for base in (10000, 500000, 1000000):
        cos, sin = np.full((2, 17, 4), np.nan, dtype="f4")
        run(cos, sin, 17, 16, base, 8, b"linear", 2, factors)
        angles = np.arange(17)[:, None] / 2 / base**(np.arange(4) / 4) / factors
        np.testing.assert_allclose(cos, np.cos(angles), atol=2e-6, rtol=0)
        np.testing.assert_allclose(sin, np.sin(angles), atol=2e-6, rtol=0)


def test_unit_guidance(tmp_path):
    so = tmp_path / "guidance.so"
    subprocess.run([os.environ.get("CC", "cc"), "-shared", "-fPIC", "-O2", "-Iinclude",
                    "src/kernels/diffusion_inference_checked.c", "-lm", "-o", str(so)],
                   cwd=ROOT, check=True)
    run = ct.CDLL(str(so)).ck_diffusion_unit_guidance_checked
    run.argtypes = [F32, F32, np.ctypeslib.ndpointer(dtype=np.float64), SIZE, SIZE]
    x = np.array([-1.25, 1e-12, 0, 400], dtype="f4")
    y = np.full(x.size, np.nan)
    scale = np.ones(1, dtype="f4")
    assert run(x, scale, y, x.size, 1) == 0
    np.testing.assert_array_equal(y, x.astype("f8"))
    before = y.copy()
    x[0], scale[0] = 2, 1.01
    assert run(x, scale, y, x.size, 1) != 0
    np.testing.assert_array_equal(y, before)


@pytest.mark.parametrize("symbol", [
    "add_forward_f32", "add_forward_bf16", "add_scaled_forward_bf16",
    "add_inplace_bf16", "add_scaled_inplace_bf16", "relu_forward",
    "relu_forward_bf16", "relu_forward_inplace_bf16", "sigmoid_forward",
    "gelu_pytorch_erf_f32_inplace", "axpy_f32", "axpy_zero_f32",
    "scal_copy_f32", "moe_accumulate_expert_f32",
])
def test_generated_elementwise(tmp_path, symbol):
    """Replay the map with an odd tail and exactly representable BF16 operands."""
    import math
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    n, alpha = 37, -0.5
    a = np.arange(-18, 19, dtype="f4") / 4
    b = np.roll(a, 9)
    bf16 = symbol.endswith("_bf16")
    pointer = "uint16_t *" if bf16 else "float *"

    def encode(values):
        return (values.view("u4") >> 16).astype("u2") if bf16 else values.copy()

    left, right, out = [encode(np.pad(v, 1, constant_values=99))
                        for v in (a, b, np.full_like(a, np.nan))]
    original = left.copy()
    bindings = {}
    if symbol.startswith("add_"):
        scaled = "scaled" in symbol
        expected = a + (alpha if scaled else 1) * b
        inplace = "inplace" in symbol
        if inplace:
            out = left
        bindings.update(a=(pointer if inplace else "const " + pointer, left[1:]),
                        b=("const " + pointer, right[1:]), y=(pointer, out[1:]),
                        alpha=("float", alpha), n=("size_t", n))
    elif symbol.startswith(("relu", "sigmoid", "gelu")):
        if symbol.startswith("relu"):
            expected = np.maximum(a, 0)
        elif symbol.startswith("sigmoid"):
            expected = 1 / (1 + np.exp(-a.astype("f8")))
        else:
            expected = [x * 0.5 * (1 + math.erf(x / math.sqrt(2))) for x in a.tolist()]
        if "inplace" in symbol:
            out = left
        bindings.update(input=("const " + pointer, left[1:]), output=(pointer, out[1:]),
                        data=(pointer, left[1:]), n=("size_t", n))
    else:
        expected = alpha * b
        if symbol in ("axpy_f32", "moe_accumulate_expert_f32"):
            out = left
            expected += a
        if symbol == "moe_accumulate_expert_f32":
            bindings.update(output=(pointer, out[1:]), expert_output=("const " + pointer, right[1:]),
                            routing_weight=("float", alpha), hidden_dim=("int", n))
        else:
            bindings.update(y=(pointer, out[1:]), x=("const " + pointer, right[1:]),
                            alpha=("float", alpha), n=("int", n))

    params = []
    call, args = _provider_call("leaf", symbol, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_leaf", "params": params}, [call],
        mode="prefill", provider_warnings="report")
    assert run(*args) == 0
    np.testing.assert_array_equal(out[[0, -1]], original[[0, -1]])
    np.testing.assert_array_equal(right, encode(np.pad(b, 1, constant_values=99)))
    if out is not left:
        np.testing.assert_array_equal(left, original)
    if bf16:
        np.testing.assert_array_equal(out[1:-1], encode(expected))
    else:
        np.testing.assert_allclose(out[1:-1], expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("symbol", [
    "ck_fp16_to_fp32_row", "ck_fp32_to_fp16_row",
    "ck_fp16_to_fp32_2d", "ck_fp32_to_fp16_2d",
    "ck_scale_f32_to_f16", "ck_fma_f32_to_f16",
    "add_forward_2d_bf16", "axpy_2d_f32",
])
def test_generated_storage(tmp_path, symbol):
    """Compare actual storage bits, including signed zero and row padding."""
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    rows, cols = (3 if "_2d" in symbol else 1), 19
    src_stride, dst_stride = cols + 3, cols + 5
    x = np.arange(rows * src_stride, dtype="f4").reshape(rows, src_stride) / 8 - 2
    bindings = {}
    if symbol == "axpy_2d_f32":
        out = np.arange(rows * dst_stride, dtype="f4").reshape(rows, dst_stride)
        expected = out.copy()
        expected[:, :cols] -= x[:, :cols] * 0.5
        bindings.update(Y=("float *", out), X=("const float *", x), alpha=("float", -0.5),
                        num_tokens=("int", rows), dim=("int", cols),
                        x_stride=("int", src_stride), y_stride=("int", dst_stride))
    elif symbol == "add_forward_2d_bf16":
        def bf16(v):
            return (v.view("u4") >> 16).astype("u2")

        other = x[:, ::-1].copy()
        out = np.full(x.shape, 0xdead, dtype="u2")
        expected = out.copy()
        expected[:, :cols] = bf16(x[:, :cols] + other[:, :cols])
        bindings.update(a=("const uint16_t *", bf16(x)), b=("const uint16_t *", bf16(other)),
                        y=("uint16_t *", out), tokens=("int", rows), dim=("int", cols),
                        aligned_dim=("int", src_stride))
    else:
        # Halfway ties in both directions, subnormals and largest finite half.
        x[0, :10] = [-0., 0., 2**-25, 3 * 2**-25, -2**-24, 2**-14,
                     1 + 2**-11, 1 + 3 * 2**-11, -1.0009, 65504.]
        widen = symbol.startswith("ck_fp16")
        out = np.full((rows, dst_stride), 99, dtype="f4" if widen else "u2")
        expected = out.copy()
        if widen:
            src = x.astype("f2")
            expected[:, :cols] = src[:, :cols].astype("f4")
            bindings["src"] = ("const uint16_t *", src.view("u2"))
        else:
            values = x
            if symbol.startswith("ck_fma"):
                b, c = np.full_like(x, 0.5), np.full_like(x, 0.25)
                values = x * b + c
                bindings.update(a=("const float *", x), b=("const float *", b),
                                c=("const float *", c))
            else:
                bindings["src"] = ("const float *", x)
                if symbol.startswith("ck_scale"):
                    values = x * -0.5
                    bindings["scale"] = ("float", -0.5)
            expected[:, :cols] = values[:, :cols].astype("f2").view("u2")
        bindings["dst"] = ("float *" if widen else "uint16_t *", out)
        if rows == 1:
            bindings["n"] = ("int", cols)
        else:
            bindings.update(rows=("int", rows), cols=("int", cols),
                            src_stride=("int", src_stride), dst_stride=("int", dst_stride))
    originals = {k: v.copy() for k, (t, v) in bindings.items() if t.startswith("const ")}
    params = []
    call, args = _provider_call("storage", symbol, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_storage", "params": params}, [call],
        mode="prefill", provider_warnings="report")
    assert run(*args) == 0
    for key, original in originals.items():
        assert original.tobytes() == bindings[key][1].tobytes()
    np.testing.assert_array_equal(out.view("u2"), expected.view("u2"))

    if symbol.endswith("_row"):
        # Sweep all finite half encodings, then test each positive midpoint
        # and its immediate FP32 neighbours with both signs.
        half = np.arange(65536, dtype="u2").view("f2")
        finite = half[np.isfinite(half)]
        if widen:
            source = finite.view("u2")
            reference = finite.astype("f4")
        else:
            positive = half[:0x7c00].astype("f4")
            ties = (positive[1:] + positive[:-1]) * 0.5
            samples = np.concatenate([positive, ties, np.nextafter(ties, np.float32(0)),
                                      np.nextafter(ties, np.float32(np.inf))])
            source = np.concatenate([samples, -samples])
            reference = source.astype("f2").view("u2")
        actual = np.empty_like(reference)
        bindings.update(src=(bindings["src"][0], source), dst=(bindings["dst"][0], actual),
                        n=("int", source.size))
        _, operands = _provider_call("storage", symbol, bindings, [])
        assert run(*operands) == 0
        np.testing.assert_array_equal(actual.view("u2"), reference.view("u2"))


@pytest.mark.parametrize("dtype", [
    "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q4_k", "q5_k", "q6_k",
])
def test_generated_dequant_row(tmp_path, dtype):
    _check_dequant(tmp_path, dtype, "row")


@pytest.mark.parametrize("dtype", ["q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q4_k", "q6_k"])
def test_generated_dequant_block(tmp_path, dtype):
    _check_dequant(tmp_path, dtype, "block")


def _check_dequant(tmp_path, dtype, kind):
    """Compare one typed block or three consecutive blocks with the original dense data."""
    from tests.test_v8_decision_provider_replay import _provider_call
    from tests.test_v8_intellect3_gguf import q4_k_blocks, q6_k_blocks, q5_0_blocks
    from tests.test_v8_intellect3_decoder_block import q5_k_blocks
    from tests.test_v8_intellect3_routed_mlp import q8_0_blocks
    from tests.test_v8_q3_k_projection import q5_1_blocks
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    rng = np.random.default_rng(405)
    factories = {
        "q4_k": q4_k_blocks, "q5_k": q5_k_blocks, "q6_k": q6_k_blocks,
        "q5_0": q5_0_blocks, "q5_1": q5_1_blocks, "q8_0": q8_0_blocks,
    }
    if dtype in factories:
        packed, reference = factories[dtype](rng, 3)
    else:
        codes = rng.integers(0, 16, size=(3, 32), dtype=np.uint8)
        scales = np.array([[0.5], [-0.125], [0.03125]], dtype="<f2")
        header = scales.view("u1")
        if dtype == "q4_1":
            offsets = np.array([[-2], [1], [-0.75]], dtype="<f2")
            header = np.column_stack((header, offsets.view("u1")))
        else:
            offsets = -8 * scales
        reference = scales.astype("f4") * codes + offsets
        packed = np.column_stack((header, codes[:, :16] | (codes[:, 16:] << 4)))
    assert packed.flags.c_contiguous
    if kind == "block":
        packed = packed.reshape(3, -1)[1]
        reference = reference.reshape(3, -1)[1]
    original = packed.copy()
    out = np.full(reference.size + 2, np.nan, dtype="f4")
    out[[0, -1]] = [-999, 999]
    params = []
    block_type = dtype.replace("_k", "_K")
    pointer = f"const block_{block_type} *" if kind == "block" else "const void *"
    source = (pointer, packed.ctypes.data)
    destination = ("float *", out[1:])
    bindings = (dict(src=source, dst=destination, n_elements=("size_t", reference.size))
                if kind == "row" else dict(block=source, output=destination))
    call, args = _provider_call("unpack", f"dequant_{dtype}_{kind}", bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_unpack", "params": params}, [call],
        mode="prefill", provider_warnings="report")
    assert run(*args) == 0
    np.testing.assert_array_equal(packed, original)
    np.testing.assert_array_equal(out[[0, -1]], [-999, 999])
    np.testing.assert_array_equal(out[1:-1], reference.ravel())


def test_generated_block_requires_exact_type():
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.codegen_checked_calls_v8 import CheckedCallCodegenError, emit_checked_calls

    for pointer in ("const void *", "const block_q5_0 *", "block_q4_0 *",
                    "const block_q4_0 **", "const block_q9_0 *"):
        params = []
        call, _ = _provider_call("typed", "dequant_q4_0_block",
                                 dict(block=(pointer, None), output=("float *", None)), params)
        plan = {"entry": {"function": "ck_test_block", "params": params},
                "mode": "prefill", "operations": [call],
                "runtime_extent_contract": {"version": 1, "lengths": {}}}
        with pytest.raises(CheckedCallCodegenError, match="invalid C type|entry argument type"):
            emit_checked_calls(plan, ROOT, provider_replay=True)


@pytest.mark.parametrize("symbol", [
    "sgd_momentum_update_f32", "sgd_momentum_update_bf16", "adamw_update_bf16",
    "gradient_accumulate_bf16", "gradient_scale_bf16", "zero_gradients_bf16",
    "zero_gradients_f32", "gelu_backward_scalar",
])
def test_generated_training_vector(tmp_path, symbol):
    """Check gradient writes and persistent optimizer buffers across two updates."""
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    n = 35
    x = np.arange(-17, 18, dtype="f4") / 8
    grad = np.roll(x, 6)
    bf16 = symbol.endswith("_bf16")
    pointer = "uint16_t *" if bf16 else "float *"

    def store(values):
        if not bf16:
            return values.copy()
        # Round the finite FP32 encoding to the nearest multiple of 65536.
        return np.rint(values.view("u4").astype("f8") / 65536).astype("u2")

    def widen(values):
        return (values.astype("u4") << 16).view("f4") if bf16 else values.copy()

    def compile_call(bindings):
        params = []
        call, args = _provider_call("train", symbol, bindings, params)
        *_, run = compile_checked_provider_replay(
            tmp_path, {"function": "ck_replay_training_vector", "params": params},
            [call], mode="backward", provider_warnings="report")
        return run, args

    g = store(grad)
    if symbol == "gelu_backward_scalar":
        result = np.full_like(x, np.nan)
        run, args = compile_call(dict(input=("const float *", x), d_output=("const float *", g),
                                      d_input=("float *", result), n=("size_t", n)))
        # Central difference of the forward tanh approximation in FP64.
        def forward(z):
            return z * 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))

        z = x.astype("f8")
        reference = grad * (forward(z + 1e-5) - forward(z - 1e-5)) / 2e-5
        assert run(*args) == 0
        np.testing.assert_allclose(result, reference, atol=5e-7, rtol=2e-6)
    elif "update" in symbol:
        weight = store(x)
        first, second = np.zeros_like(x), np.zeros_like(x)
        adam = symbol.startswith("adamw")
        bindings = dict(grad=("const " + pointer, g), weight=(pointer, weight),
                        numel=("size_t", n), lr=("float", 0.125), weight_decay=("float", 0.25))
        if adam:
            bindings.update(m=("float *", first), v=("float *", second), beta1=("float", 0.5),
                            beta2=("float", 0.75), eps=("float", 0.03125), step=("int", 1))
        else:
            bindings.update(velocity=("float *", first), momentum=("float", 0.5))
        run, args = compile_call(bindings)
        m, v, w = first.copy(), second.copy(), x.copy()
        for step in (1, 2):
            if adam:
                bindings["step"] = ("int", step)
                _, args = _provider_call("train", symbol, bindings, [])
                m = 0.5 * m + 0.5 * grad
                v = 0.75 * v + 0.25 * grad**2
                update = (m / (1 - 0.5**step)) / (np.sqrt(v / (1 - 0.75**step)) + 0.03125)
            else:
                m = 0.5 * m + grad
                update = m
            expected = store(w - 0.125 * (update + 0.25 * w))
            assert run(*args) == 0
            np.testing.assert_array_equal(weight, expected)
            np.testing.assert_array_equal(first, m)
            np.testing.assert_array_equal(second, v)
            w = widen(expected)
    else:
        out = store(x)
        bindings = dict(numel=("size_t", n))
        if symbol.startswith("gradient_accumulate"):
            bindings.update(dst=(pointer, out), src=("const " + pointer, g))
            expected = x + grad
        else:
            bindings.update(grad=(pointer, out))
            expected = np.zeros_like(x)
            if symbol.startswith("gradient_scale"):
                bindings.update(scale=("float", -0.75))
                expected = -0.75 * x
        run, args = compile_call(bindings)
        assert run(*args) == 0
        np.testing.assert_array_equal(out, store(expected))
    np.testing.assert_array_equal(g, store(grad))


@pytest.mark.parametrize("symbol", [
    "rope_backward_inplace", "rope_forward", "rope_forward_with_rotary_dim",
    "rope_forward_strided", "rope_forward_strided_with_rotary_dim",
    "rope_forward_qk_strided", "rope_forward_qk_strided_with_rotary_dim",
    "rope_forward_qk_with_rotary_dim_cache_stride", "rope_forward_bf16",
    "rope_forward_bf16_with_rotary_dim", "rope_forward_qk_bf16",
    "rope_forward_qk_bf16_with_rotary_dim",
])
def test_generated_rotary_cache(tmp_path, symbol):
    """Apply a complex rotation with distinct head strides and nonzero offset."""
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    partial = "rotary_dim" in symbol
    strided = "strided" in symbol
    pairwise = symbol.endswith("cache_stride")
    inverse = symbol == "rope_backward_inplace"
    bf16 = "bf16" in symbol
    tokens, width, padded, offset = 3, 18, 24, 2
    rotary = 10 if partial else width
    cache_width = 16 if pairwise else rotary
    half = rotary // 2
    rng = np.random.default_rng(611)
    theta = rng.uniform(-3, 3, (offset + tokens, cache_width // 2))
    cos, sin = np.cos(theta).astype("f4"), np.sin(theta).astype("f4")
    phase = (cos.astype("f8") + 1j * sin)[offset:, :half]
    if inverse:
        phase = phase.conjugate()
    dims = dict(num_tokens=tokens, num_heads=4, num_kv_heads=2,
                head_dim=width, aligned_head_dim=padded, pos_offset=offset,
                head_stride_tokens=5, q_stride_tokens=5, k_stride_tokens=7,
                rotary_dim=rotary, cache_rotary_dim=cache_width)
    bindings = {key: ("int", value) for key, value in dims.items()}
    bindings.update(cos_cache=("const float *", cos), sin_cache=("const float *", sin))
    expected = {}
    scratch = []
    for name in (("q", "k") if "_qk_" in symbol else ("d_x" if inverse else "x",)):
        heads = dims["num_kv_heads" if name == "k" else "num_heads"]
        stride = dims[("head" if name == "x" else name) + "_stride_tokens"] if strided else tokens
        data = rng.integers(-32, 33, (heads, stride, padded)).astype("f4") / 8
        reference = data.copy()
        first = slice(0, rotary, 2) if pairwise else slice(0, half)
        second = slice(1, rotary, 2) if pairwise else slice(half, rotary)
        active = reference[:, :tokens]
        rotated = (active[..., first].astype("f8") + 1j * active[..., second]) * phase
        active[..., first], active[..., second] = rotated.real, rotated.imag
        if inverse:
            active[..., width:] = 0
        if bf16:
            buf = np.full(data.size + 2, -999, dtype="f4")
            scratch.append(buf)
            key = "scratch" if name == "x" else "scratch_" + name
            bindings[key] = ("float *", buf[1:])
            data = (data.view("u4") >> 16).astype("u2")
            reference = np.rint(reference.view("u4").astype("f8") / 65536).astype("u2")
        bindings[name] = ("uint16_t *" if bf16 else "float *", data)
        expected[name] = reference
    params = []
    call, args = _provider_call("rotary", symbol, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_rotary", "params": params}, [call],
        mode="backward" if inverse else "prefill", provider_warnings="report")
    assert run(*args) == 0
    for name, reference in expected.items():
        if bf16:
            np.testing.assert_array_equal(bindings[name][1], reference)
        else:
            np.testing.assert_allclose(bindings[name][1], reference, atol=6e-7, rtol=1e-6)
    for buf in scratch:
        np.testing.assert_array_equal(buf[[0, -1]], [-999, -999])
    np.testing.assert_array_equal(cos, np.cos(theta).astype("f4"))
    np.testing.assert_array_equal(sin, np.sin(theta).astype("f4"))


@pytest.mark.parametrize("provider", [
    "mrope_qk_vision", "mrope_qk_vision_bf16_storage", "mrope_qk_vision_fp16_storage",
    "mrope_qk_vision_serial", "mrope_qk_vision_bf16_storage_serial",
    "mrope_qk_vision_fp16_storage_serial", "rope_forward_q_split_direct_f32",
    "rope_forward_qk_split_direct_compat", "rope_forward_qk_split_direct_token_range_f32",
    "rope_forward_qk_split_recurrence_token_range_f32",
])
def test_generated_rotary_positions(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    vision = provider.startswith("mrope")
    ranged = "token_range" in provider
    tokens, width, rotary = 5, 12, 8
    rng = np.random.default_rng(462)
    q = rng.integers(-32, 33, size=(4, tokens, width)).astype("f4") / 8
    k = rng.integers(-32, 33, size=(2, tokens, width)).astype("f4") / 8
    factors = np.array([1, 2, 1.5, 0.5], dtype="f4")
    positions = np.array([[1, 2, 0, 3, 5], [0, 1, 3, 2, 4], [0]*5, [0]*5], dtype="i4")
    dims = dict(num_heads=4, num_kv_heads=2, num_tokens=tokens, head_dim=width,
                aligned_head_dim=width, n_dims=rotary, rotary_dim=rotary, pos_offset=3,
                section_0=2, section_1=2, section_2=0, section_3=0, n_ctx_orig=128,
                use_freq_factors=1, token_begin=1, token_end=4)
    scalars = dict(freq_base=256., freq_scale=1., ext_factor=0., attn_factor=1.,
                   beta_fast=32., beta_slow=1.)
    bindings = {name: ("int", n) for name, n in dims.items()}
    bindings.update({name: ("float", v) for name, v in scalars.items()})
    bindings.update(q=("float *", q), k=("float *", k),
                    positions=("const int32_t *", positions),
                    freq_factors=("const float *", factors))
    half = rotary // 2
    if vision:
        # Each spatial axis starts at its own base frequency.
        angle = positions[:2].T[:, :, None] * 256.**(-np.arange(2) / 2)
        angle = angle.reshape(tokens, half)
    else:
        angle = np.arange(3, 3 + tokens)[:, None] * 256.**(-np.arange(half) / half) / factors
        if ranged:
            angle[[0, -1]] = 0

    def reference(data):
        result = data.copy()
        rotated = (data[..., :half].astype("f8") + 1j * data[..., half:rotary]) * np.exp(1j * angle)
        result[..., :half], result[..., half:rotary] = rotated.real, rotated.imag
        if "bf16_storage" in provider:
            return (np.rint(result.view("u4").astype("f8") / 65536).astype("u4") << 16).view("f4")
        if "fp16_storage" in provider:
            return result.astype("f2").astype("f4")
        return result

    expected_q = reference(q)
    expected_k = k.copy() if provider == "rope_forward_q_split_direct_f32" else reference(k)
    params = []
    call, args = _provider_call("positions", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_positions", "params": params}, [call],
        mode="prefill", provider_warnings="report")
    assert run(*args) == 0
    for data, expected in ((q, expected_q), (k, expected_k)):
        if "storage" in provider:
            np.testing.assert_array_equal(data, expected)
        else:
            np.testing.assert_allclose(data, expected, atol=8e-7, rtol=1e-6)


def test_generated_rotary_bf16_rows(tmp_path):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    def rounded(x):
        return (np.rint(x.view("u4").astype("f8") / 65536).astype("u4") << 16).view("f4")

    x = rounded(np.linspace(-2, 2, 48, dtype="f4").reshape(3, 2, 8))
    angles = np.arange(12, dtype="f4").reshape(3, 4) / 4
    c, s = rounded(np.cos(angles)), rounded(np.sin(angles))
    out = np.full_like(x, -999)
    bindings = dict(input=("const float *", x), cosine=("const float *", c),
                    sine=("const float *", s), output=("float *", out),
                    input_elements=("size_t", x.size), table_elements=("size_t", c.size),
                    output_elements=("size_t", out.size), tokens=("size_t", 3),
                    heads=("size_t", 2), head_dim=("size_t", 8))
    params = []
    call, args = _provider_call("rows", "rope_pairwise_rows_bf16_storage_checked", bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_rotary_rows", "params": params}, [call],
        mode="prefill", provider_warnings="report")
    last = x.flat[-1]
    x.flat[-1] = 1.001
    assert run(*args) == -3
    assert (out == -999).all()
    x.flat[-1] = last
    a, b = x[..., ::2], x[..., 1::2]
    c, s = c[:, None], s[:, None]
    left = rounded(rounded(a * c) - rounded(b * s))
    right = rounded(rounded(b * c) + rounded(a * s))
    assert run(*args) == 0
    np.testing.assert_array_equal(out[..., ::2], left)
    np.testing.assert_array_equal(out[..., 1::2], right)


def _time_mix_reference(initial=None):
    heads, width = 2, 8
    dim = heads * width
    ranks = dict(w=3, a=4, g=5, v=6)
    rng = np.random.default_rng(297)
    arrays = dict(initial or {})

    def sample(name, *shape):
        if name not in arrays:
            arrays[name] = rng.normal(scale=0.3, size=shape).astype("f4")
        return arrays[name].astype("f8")

    r, raw, value, first, kk, ka, gain, bias = [
        sample(k, dim) for k in ("r", "k_raw", "v_in", "v_first_in", "k_k", "k_a", "ln_w", "ln_b")]
    rk = sample("rk", heads, width)
    state = sample("state_in", heads, width, width)

    def logistic(x):
        return 1 / (1 + np.exp(-x))

    def projection(key):
        rank = ranks[key]
        low = sample("x" + key, dim) @ sample(key + "1", dim, rank)
        high = sample(key + "2", rank, dim)
        if key == "g":
            return logistic(low) @ high
        return (np.tanh(low) if key == "w" else low) @ high + sample(key + "0", dim)

    decay = np.exp(-logistic(projection("w")) / np.sqrt(np.e))
    a, gate = logistic(projection("a")), projection("g")
    mixed = value + (first - value) * logistic(projection("v"))
    scaled = raw * (1 + (a - 1) * ka)
    norm = (raw * kk).reshape(heads, width)
    norm /= np.linalg.norm(norm, axis=1, keepdims=True)
    expected = np.empty_like(state)
    y = np.empty_like(r)
    for h in range(heads):
        idx = slice(h * width, (h + 1) * width)
        delta = np.outer(-norm[h], norm[h] * a[idx])
        expected[h] = (state[h] * decay[idx] + state[h] @ delta
                       + np.outer(mixed[idx], scaled[idx]))
        out = expected[h] @ r[idx]
        z = (out - out.mean()) / np.sqrt(out.var() + 1e-5 * width)
        y[idx] = (z * gain[idx] + bias[idx] + (r[idx] * scaled[idx] @ rk[h]) * mixed[idx]) * gate[idx]

    return arrays, ranks, expected, y, first


def test_generated_time_mix_tail(tmp_path):
    """Compare the recurrent state, residual value and preprojection, then reject short scratch."""
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    arrays, ranks, expected, y, first = _time_mix_reference()
    heads, width, _ = expected.shape
    dim = heads * width
    bindings = {k: ("const float *", v) for k, v in arrays.items()}
    for key, size in dict(dim=dim, num_heads=heads, head_dim=width,
                          **{"rank_" + k: v for k, v in ranks.items()}).items():
        bindings[key] = ("int", size)
    outputs = {"state_out": expected, "y_preproj": y, "v_first_out": first}
    for name, reference in outputs.items():
        bindings[name] = ("float *", np.full_like(reference, np.nan, dtype="f4"))
    bindings.update(norm_eps=("float", 1e-5), scratch=("float *", np.empty(7 * dim, dtype="f4")),
                    scratch_elems=("size_t", 7 * dim))
    params = []
    call, args = _provider_call("tail", "rwkv7_time_mix_tail_f32", bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_tail", "params": params}, [call],
        mode="decode", provider_warnings="report")
    assert run(*args[:-1], 7 * dim - 1) != 0
    assert all(np.isnan(bindings[key][1]).all() for key in outputs)
    assert run(*args) == 0
    for name, reference in outputs.items():
        np.testing.assert_allclose(bindings[name][1], reference, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("provider", [
    "gemm_nt_q4_k_packed_u8_q8_k",
    "pack_q4_k_to_packed_u8",
    "gemm_nt_q4_k_packed_meta_q8_k",
    "gemm_nt_q4_k_packed_meta_q8_k_tile",
    "gemm_nt_q4_k_packed_meta_q8_k_threaded",
    "gemm_nt_q4_k_packed_meta_q8_k_threaded_nsplit",
    "pack_q4_k_to_packed_meta",
    "gemm_nt_q4_k_packed_meta_x8_q8_k",
    "gemm_nt_q4_k_packed_meta_x8_q8_k_superblock_order",
    "gemm_nt_q4_k_packed_meta_x8_q8_k_gemv_order",
    "gemm_nt_q4_k_packed_meta_x8_q8_k_gemv_order_m2",
    "gemm_nt_q4_k_packed_meta_x8_q8_k_gemv_order_m2_strided",
    "gemm_nt_q4_k_packed_meta_x8_q8_k_threaded_nsplit",
    "gemm_nt_q4_k_packed_meta_x8_q8_k_threaded_mreuse",
    "gemm_nt_q4_k_packed_meta_x8_q8_k_threaded_mtile",
    "gemm_nt_q4_k_packed_meta_x8_q8_k_split_min_threaded_mreuse",
    "gemm_nt_q4_k_packed_meta_x8_q8_k_split_min_threaded_4m",
    "gemm_nt_q4_k_packed_meta_x8_q8_k_split_min_threaded_8m",
    "pack_q4_k_to_packed_meta_x8",
    "gemm_nt_q4_k_packed_meta_x16_q8_k_threaded_mreuse",
    "gemm_nt_q4_k_packed_meta_x16_q8_k_threaded_mtile",
    "pack_q4_k_to_packed_meta_x16",
    "gemm_nt_q4_k_packed_u8_x16_q8_k_threaded_mtile",
    "pack_q4_k_to_packed_u8_x16",
])
def test_generated_packed_projection(tmp_path, provider, monkeypatch):
    """Build both sides of the packed interface independently of the native packer."""
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    monkeypatch.setenv("CK_NUM_THREADS", "2")
    rng = np.random.default_rng(453)
    packing = provider.startswith("pack_")
    fmt = provider.split("_packed_")[1].split("_q8_k")[0]
    width = int(fmt.split("_x")[1]) if "_x" in fmt else 1
    m, n, blocks = 2 if "m2" in provider else 9, 19, 2
    k = 256 * blocks
    codes = rng.integers(0, 16, (n, blocks, 8, 32), dtype="u1")
    scales, mins = rng.integers(0, 64, (2, n, blocks, 8), dtype="u1")
    d, dm = rng.integers(1, 4, (2, n, blocks, 1)).astype("<f2") / np.float16(1024)
    low, high = codes[:, :, ::2], codes[:, :, 1::2]
    nibbles = (low | (high << 4)).reshape(n, blocks, 128)
    header = [d.view("u1"), dm.view("u1")]
    raw = np.concatenate(header + [
        scales[..., :4] | ((scales[..., 4:] >> 4) << 6),
        mins[..., :4] | ((mins[..., 4:] >> 4) << 6),
        (scales[..., 4:] & 15) | (mins[..., 4:] << 4), nibbles], axis=-1)
    payload = codes.reshape(n, blocks, 256) if fmt.startswith("u8") else nibbles
    fields = header + [scales, mins, payload]
    expected = bytearray()
    for start in range(0, n, width):
        active = min(width, n - start)
        for block in range(blocks):
            for field in fields:
                expected.extend(field[start:start + active, block].tobytes())
                expected.extend(bytes((width - active) * field.shape[-1]))
            if width > 1:
                expected.extend(bytes([active]) + bytes(width - 1))
    packed = np.frombuffer(expected, dtype="u1")
    dims = dict(M=m, N=n, K=k, active_threads=2, tile_m=4, m0=1, m1=m-1,
                n0=2, n1=n-1, output_stride=n+3)
    bindings = {key: ("int", value) for key, value in dims.items()}
    if packing:
        dest = np.full(packed.size + 32, 0xCA, dtype="u1")
        bindings.update(src=("const void *", raw.ctypes.data),
                        dst=("void *", dest[16:].ctypes.data))
    else:
        q = rng.integers(-127, 128, (m, blocks, 256), dtype="i1")
        sums = q.reshape(m, blocks, 16, 16).sum(axis=-1, dtype="<i2")
        scale = rng.integers(1, 4, (m, blocks, 1)).astype("<f4") / 128
        a = np.concatenate([scale.view("u1"), q.view("u1"), sums.view("u1")], axis=-1)
        bias = rng.normal(size=n).astype("f4")
        stride = dims["output_stride"] if provider.endswith("_strided") else n
        out = np.full((m, stride), np.nan, dtype="f4")
        bindings.update(A_q8=("const void *", a.ctypes.data), bias=("const float *", bias),
                        C=("float *", out))
        for suffix in ("", "_x8", "_x16", "_u8_x16"):
            bindings["B_packed" + suffix] = ("const void *", packed.ctypes.data)
    params = []
    call, args = _provider_call("projection", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_projection", "params": params}, [call],
        mode="prefill", provider_warnings="report")
    assert run(*args) == 0
    if packing:
        np.testing.assert_array_equal(dest[16:-16], packed)
        assert (dest[:16] == 0xCA).all() and (dest[-16:] == 0xCA).all()
    else:
        w = ((d.astype("f8") * scales)[..., None] * codes
             - (dm.astype("f8") * mins)[..., None])
        dense = (scale.astype("f8") * q).reshape(m, k) @ w.reshape(n, k).T + bias
        reference = np.full(out.shape, np.nan)
        tile = np.s_[1:m-1, 2:n-1] if provider.endswith("_tile") else np.s_[:, :n]
        reference[tile] = dense[tile]
        np.testing.assert_allclose(out, reference, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("provider", [
    "gemm_nt_q5_0_q8_0_m2n4",
    "gemm_nt_q5_0_q8_0_m2n4_tile",
    "gemm_nt_q5_0_q8_0_m4n2",
    "gemm_nt_q5_0_q8_0_m4n2_tile",
    "gemm_nt_q5_0_ref",
    "gemm_q5_0",
    "gemv_q5_0_backward",
    "gemv_q5_0_backward_ref",
    "gemv_q5_0_parallel",
    "gemv_q5_0_parallel_simd",
    "gemv_q5_0_q8_0_checked_cpu",
    "gemv_q5_0_q8_0_pair_checked_cpu",
    "gemv_q5_0_q8_0_parallel_simd",
    "gemv_q5_0_ref",
    "vec_dot_q5_0_q8_0",
    "vec_dot_q5_0_q8_0_avx2",
    "vec_dot_q5_0_q8_0_ref",
])
def test_generated_q5_projection(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from tests.test_v8_intellect3_gguf import q5_0_blocks
    from tests.test_v8_intellect3_routed_mlp import q8_0_blocks
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    rng = np.random.default_rng(513)
    m, n, k = 7, 5, 96
    nt = provider.startswith("gemm_nt")
    back = "backward" in provider
    dot = provider.startswith("vec_dot")
    rows = n if nt else m
    w, dense = q5_0_blocks(rng, rows * k // 32)
    weights = dense.reshape(rows, k).astype("f8")
    a, decoded = q8_0_blocks(rng, m * k // 32)
    quantized = decoded.reshape(m, k).astype("f8")
    x = rng.normal(size=(m, k)).astype("f4")
    bias = rng.normal(size=n).astype("f4")
    dy = rng.normal(size=m).astype("f4")
    dims = dict(M=m, N=n, K=k, rows=m, width=k, n=k, ith=1, nth=3, ldc=n+3)
    bindings = {name: ("int", value) for name, value in dims.items()}
    for key in ("vx", "B", "B_q5", "W", "weights"):
        bindings[key] = ("const void *", w.ctypes.data)
    for key in ("vy", "A_q8", "input", "x_q8", "x0", "x1"):
        bindings[key] = ("const void *", a.ctypes.data + (k // 32 * 34 if key == "x1" else 0))
    for key, value in dict(A=x, X=x, x=x[0], dY=dy, bias=bias).items():
        bindings[key] = ("const float *", value)
    vectors = quantized if "q8_0" in provider else x.astype("f8")
    product = vectors @ weights.T
    if dot:
        expected = {"s": product[0, :1]}
    elif nt:
        y = product + bias
        if provider.endswith("_tile"):
            y = np.pad(y, ((0, 0), (0, 3)), constant_values=np.nan)
        expected = {"C": y}
    elif back:
        expected = {"dX": dy @ weights}
    elif provider == "gemm_q5_0":
        expected = {"Y": product[:n]}
    elif "_pair_" in provider:
        expected = {"out0": product[0], "out1": product[1]}
    elif "checked" in provider:
        expected = {"out": product[0]}
    else:
        if "parallel" in provider:
            product[0, :3] = product[0, 6:] = np.nan
        expected = {"y": product[0]}
    for name, reference in expected.items():
        bindings[name] = ("float *", np.full(reference.shape, np.nan, dtype="f4"))
    params = []
    call, args = _provider_call("q5", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_q5", "params": params}, [call],
        mode="backward" if back else "prefill", provider_warnings="report")
    assert run(*args) == 0
    for name, reference in expected.items():
        np.testing.assert_allclose(bindings[name][1], reference, atol=1e-7, rtol=1e-5)
