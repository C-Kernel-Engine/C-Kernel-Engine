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
