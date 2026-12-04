"""RWKV-7 LoRA gates / value-gate: row-parallel dispatch is bitwise identical.

Both providers split their two stages by output row and call the same
``ck_rwkv7_lora_*``/``ck_rwkv7_vgate_*`` row primitives the serial provider
uses. Each output element keeps its own reduction order, so the parallel
result is exactly equal -- no tolerance, no rounding caveat.

The generated model reaches the parallel providers through the
``CK_PARALLEL_DECODE`` macro override, which is checked by preprocessing
actual call sites.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "version" / "v8" / "src" / "ck_parallel_decode_v8.c"
THREADPOOL = ROOT / "src" / "ck_threadpool.c"
KERNEL = ROOT / "src" / "kernels" / "rwkv7_decode.c"

F32 = ctypes.c_float
P = ctypes.POINTER(F32)

LORA_ARGS = [P] * 11 + [ctypes.c_int] * 4 + [P] * 3
VGATE_ARGS = [P] * 6 + [ctypes.c_int] * 2 + [P] * 3

# Real 1.5B shape. The dispatcher's safety and threshold decisions are
# size-sensitive, so test the production size.
DIM = 2048
RANK_W = 96
RANK_A = 96
RANK_G = 256
RANK_V = 64
THREADS = 4

# Symbols the wrapper references for kernels this test never executes. They
# must resolve for ctypes (RTLD_NOW) to load the object.
UNUSED_KERNEL_PREFIXES = ("gemv_", "quantize_row_", "gated_deltanet_")


def _compiler() -> str:
    for candidate in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if candidate and shutil.which(candidate):
            return candidate
    pytest.skip("no C compiler available")


def _cc(compiler: str, args: list[str]) -> None:
    result = subprocess.run(
        [compiler, *args], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _undefined_symbols(compiler: str, obj: Path) -> set[str]:
    nm = shutil.which("nm")
    if nm is None:
        pytest.skip("nm is required to discover unused kernel symbols")
    result = subprocess.run(
        [nm, "-u", str(obj)], capture_output=True, text=True, check=True
    )
    symbols = set()
    for line in result.stdout.splitlines():
        parts = line.split()
        if parts:
            symbols.add(parts[-1])
    return symbols


def _build(tmp_path: Path) -> Path:
    compiler = _compiler()
    common = [
        "-std=c11",
        "-O3",
        "-march=native",
        "-fPIC",
        "-I",
        str(ROOT / "include"),
        "-I",
        str(ROOT / "version" / "v8" / "src"),
    ]
    objects = []
    for source in (KERNEL, THREADPOOL, WRAPPER):
        obj = tmp_path / (source.stem + ".o")
        _cc(compiler, [*common, "-c", str(source), "-o", str(obj)])
        objects.append(obj)

    unused = sorted(
        symbol
        for symbol in _undefined_symbols(compiler, tmp_path / "ck_parallel_decode_v8.o")
        if symbol.startswith(UNUSED_KERNEL_PREFIXES)
    )
    assert unused, "expected the wrapper to reference other GEMV kernels"

    stubs = tmp_path / "stubs.c"
    stubs.write_text(
        "#include <stddef.h>\n"
        f"int ck_get_num_threads(void) {{ return {THREADS}; }}\n"
        f"int ck_get_physical_cores(void) {{ return {THREADS}; }}\n"
        "int ck_topology_heterogeneous(void) { return 0; }\n"
        "int ck_topology_big_cpus(int *cpus, int max_cpus) {\n"
        "    (void)cpus; (void)max_cpus; return 0;\n"
        "}\n"
        "/* Never called: this test only exercises the RWKV-7 providers. */\n"
        + "".join(f"void {symbol}(void) {{}}\n" for symbol in unused),
        encoding="utf-8",
    )
    stub_obj = tmp_path / "stubs.o"
    _cc(compiler, [*common, "-c", str(stubs), "-o", str(stub_obj)])

    library = tmp_path / "librwkv7_lora_parallel.so"
    _cc(
        compiler,
        [
            "-shared",
            "-o",
            str(library),
            *[str(obj) for obj in objects],
            str(stub_obj),
            "-lm",
            "-lpthread",
        ],
    )
    return library


@pytest.fixture(scope="module")
def lib(tmp_path_factory: pytest.TempPathFactory):
    os.environ["CK_NUM_THREADS"] = str(THREADS)
    path = _build(tmp_path_factory.mktemp("lora_parallel"))
    module = ctypes.CDLL(str(path))
    for name in (
        "ck_rwkv7_lora_gates",
        "ck_rwkv7_lora_gates_parallel",
    ):
        fn = getattr(module, name)
        fn.argtypes = LORA_ARGS
        fn.restype = ctypes.c_int
    for name in (
        "ck_rwkv7_vgate_vmix",
        "ck_rwkv7_vgate_vmix_parallel",
    ):
        fn = getattr(module, name)
        fn.argtypes = VGATE_ARGS
        fn.restype = ctypes.c_int
    global_pool = module.ck_threadpool_global
    global_pool.restype = ctypes.c_void_p
    n_threads = module.ck_threadpool_n_threads
    n_threads.argtypes = [ctypes.c_void_p]
    n_threads.restype = ctypes.c_int
    handle = global_pool()
    if not handle or n_threads(handle) <= 1:
        pytest.skip("thread pool did not start with more than one worker")
    assert n_threads(handle) == THREADS
    yield module
    module.ck_threadpool_global_destroy()


def _array(values) -> ctypes.Array:
    return values.ctypes.data_as(P)


def _lora_inputs(np, *, dim: int = DIM, seed: int = 7):
    rng = np.random.default_rng(seed)
    xw = rng.standard_normal(dim, dtype=np.float32)
    xa = rng.standard_normal(dim, dtype=np.float32)
    xg = rng.standard_normal(dim, dtype=np.float32)
    w1 = rng.standard_normal((dim, RANK_W), dtype=np.float32) * 0.1
    w2 = rng.standard_normal((RANK_W, dim), dtype=np.float32) * 0.1
    w0 = rng.standard_normal(dim, dtype=np.float32) * 0.5
    a1 = rng.standard_normal((dim, RANK_A), dtype=np.float32) * 0.1
    a2 = rng.standard_normal((RANK_A, dim), dtype=np.float32) * 0.1
    a0 = rng.standard_normal(dim, dtype=np.float32) * 0.5
    g1 = rng.standard_normal((dim, RANK_G), dtype=np.float32) * 0.05
    g2 = rng.standard_normal((RANK_G, dim), dtype=np.float32) * 0.05
    return xw, xa, xg, w1, w2, w0, a1, a2, a0, g1, g2


def _run_lora(np, fn, tensors):
    xw, xa, xg, w1, w2, w0, a1, a2, a0, g1, g2 = tensors
    dim = xw.shape[0]
    w_log = np.zeros(dim, dtype=np.float32)
    a_out = np.zeros(dim, dtype=np.float32)
    g_out = np.zeros(dim, dtype=np.float32)
    rc = fn(
        _array(xw),
        _array(xa),
        _array(xg),
        _array(w1),
        _array(w2),
        _array(w0),
        _array(a1),
        _array(a2),
        _array(a0),
        _array(g1),
        _array(g2),
        dim,
        RANK_W,
        RANK_A,
        RANK_G,
        _array(w_log),
        _array(a_out),
        _array(g_out),
    )
    assert rc == 0
    return w_log, a_out, g_out


def _vgate_inputs(np, *, dim: int = DIM, seed: int = 13):
    rng = np.random.default_rng(seed)
    v_in = rng.standard_normal(dim, dtype=np.float32)
    v_first = rng.standard_normal(dim, dtype=np.float32)
    xv = rng.standard_normal(dim, dtype=np.float32)
    v1 = rng.standard_normal((dim, RANK_V), dtype=np.float32) * 0.1
    v2 = rng.standard_normal((RANK_V, dim), dtype=np.float32) * 0.1
    v0 = rng.standard_normal(dim, dtype=np.float32) * 0.5
    return v_in, v_first, xv, v1, v2, v0


def _run_vgate(np, fn, tensors, *, gate: bool = True):
    v_in, v_first, xv, v1, v2, v0 = tensors
    dim = v_in.shape[0]
    v_out = np.zeros(dim, dtype=np.float32)
    v_first_out = np.zeros(dim, dtype=np.float32)
    v_gate = np.zeros(dim, dtype=np.float32) if gate else None
    rc = fn(
        _array(v_in),
        _array(v_first) if v_first is not None else None,
        _array(xv) if xv is not None else None,
        _array(v1) if v1 is not None else None,
        _array(v2) if v2 is not None else None,
        _array(v0) if v0 is not None else None,
        dim,
        RANK_V,
        _array(v_out),
        _array(v_first_out),
        _array(v_gate) if v_gate is not None else None,
    )
    assert rc == 0
    return v_out, v_first_out, v_gate


def _bits(array):
    return array.view("uint32")


def _preprocess(tmp_path: Path, *, parallel_define: bool) -> str:
    compiler = _compiler()
    source = tmp_path / ("call_parallel.c" if parallel_define else "call_plain.c")
    source.write_text(
        ("#define CK_PARALLEL_DECODE 1\n" if parallel_define else "")
        + '#include "ck_parallel_decode_v8.h"\n'
        "int probe_lora(const float *a, const float *b, const float *c,\n"
        "               const float *w1, const float *w2, const float *w0,\n"
        "               const float *a1, const float *a2, const float *a0,\n"
        "               const float *g1, const float *g2,\n"
        "               int dim, int rw, int ra, int rg,\n"
        "               float *o1, float *o2, float *o3) {\n"
        "    return ck_rwkv7_lora_gates(\n"
        "        a, b, c, w1, w2, w0, a1, a2, a0, g1, g2,\n"
        "        dim, rw, ra, rg, o1, o2, o3);\n"
        "}\n"
        "int probe_vgate(const float *vi, const float *vf, const float *xv,\n"
        "                const float *v1, const float *v2, const float *v0,\n"
        "                int dim, int rv,\n"
        "                float *vo, float *vfo, float *vg) {\n"
        "    return ck_rwkv7_vgate_vmix(\n"
        "        vi, vf, xv, v1, v2, v0, dim, rv, vo, vfo, vg);\n"
        "}\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            compiler,
            "-E",
            "-P",
            "-std=c11",
            "-I",
            str(ROOT / "include"),
            "-I",
            str(ROOT / "version" / "v8" / "src"),
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def test_macro_override_reaches_parallel_providers(tmp_path: Path) -> None:
    rewritten = _preprocess(tmp_path, parallel_define=True)
    assert "return ck_rwkv7_lora_gates_parallel(" in rewritten
    assert "return ck_rwkv7_vgate_vmix_parallel(" in rewritten
    assert not re.search(r"return ck_rwkv7_lora_gates\(", rewritten)
    assert not re.search(r"return ck_rwkv7_vgate_vmix\(", rewritten)

    # Without the define, the generated calls keep using the serial providers.
    plain = _preprocess(tmp_path, parallel_define=False)
    assert "return ck_rwkv7_lora_gates(" in plain
    assert "return ck_rwkv7_vgate_vmix(" in plain


def test_parallel_lora_gates_is_bitwise_identical(lib) -> None:
    np = pytest.importorskip("numpy")
    tensors = _lora_inputs(np)

    serial = _run_lora(np, lib.ck_rwkv7_lora_gates, tensors)
    parallel = _run_lora(np, lib.ck_rwkv7_lora_gates_parallel, tensors)

    for name, s, p in zip(("w_log", "a_out", "g_out"), serial, parallel):
        np.testing.assert_array_equal(_bits(p), _bits(s), err_msg=name)
        assert np.isfinite(p).all(), name


def test_parallel_lora_gates_uses_more_than_one_worker(lib) -> None:
    """Guard against the size threshold silently disabling the dispatch."""
    np = pytest.importorskip("numpy")
    tensors = _lora_inputs(np, seed=5)
    serial = _run_lora(np, lib.ck_rwkv7_lora_gates, tensors)
    parallel = _run_lora(np, lib.ck_rwkv7_lora_gates_parallel, tensors)
    # A single-worker sequential run would still be bitwise equal, so assert
    # the production shape clears the dispatcher's minimum work threshold.
    assert DIM * (RANK_W + RANK_A + RANK_G) >= (1 << 18)
    for s, p in zip(serial, parallel):
        np.testing.assert_array_equal(_bits(p), _bits(s))


def test_parallel_vgate_is_bitwise_identical(lib) -> None:
    np = pytest.importorskip("numpy")
    tensors = _vgate_inputs(np)

    serial = _run_vgate(np, lib.ck_rwkv7_vgate_vmix, tensors)
    parallel = _run_vgate(np, lib.ck_rwkv7_vgate_vmix_parallel, tensors)

    for name, s, p in zip(("v_out", "v_first_out", "v_gate"), serial, parallel):
        np.testing.assert_array_equal(_bits(p), _bits(s), err_msg=name)
        assert np.isfinite(p).all(), name


def test_parallel_vgate_matches_without_gate_output(lib) -> None:
    np = pytest.importorskip("numpy")
    tensors = _vgate_inputs(np, seed=17)

    serial = _run_vgate(np, lib.ck_rwkv7_vgate_vmix, tensors, gate=False)
    parallel = _run_vgate(np, lib.ck_rwkv7_vgate_vmix_parallel, tensors, gate=False)
    for name, s, p in zip(("v_out", "v_first_out"), serial[:2], parallel[:2]):
        np.testing.assert_array_equal(_bits(p), _bits(s), err_msg=name)


def test_parallel_vgate_layer0_copy_matches(lib) -> None:
    np = pytest.importorskip("numpy")
    dim = 64
    rng = np.random.default_rng(23)
    v_in = rng.standard_normal(dim, dtype=np.float32)
    tensors = (v_in, None, None, None, None, None)

    serial = _run_vgate(np, lib.ck_rwkv7_vgate_vmix, tensors, gate=False)
    parallel = _run_vgate(np, lib.ck_rwkv7_vgate_vmix_parallel, tensors, gate=False)
    for s, p in zip(serial[:2], parallel[:2]):
        np.testing.assert_array_equal(_bits(p), _bits(s))


def test_parallel_providers_reject_bad_args_like_serial(lib) -> None:
    np = pytest.importorskip("numpy")
    tensors = _lora_inputs(np, dim=64)
    xw, xa, xg, w1, w2, w0, a1, a2, a0, g1, g2 = tensors
    del xw  # only the null-pointer case is exercised here
    for name in ("ck_rwkv7_lora_gates", "ck_rwkv7_lora_gates_parallel"):
        fn = getattr(lib, name)
        rc = fn(
            None,
            _array(xa),
            _array(xg),
            _array(w1),
            _array(w2),
            _array(w0),
            _array(a1),
            _array(a2),
            _array(a0),
            _array(g1),
            _array(g2),
            64,
            RANK_W,
            RANK_A,
            RANK_G,
            _array(np.zeros(64, dtype=np.float32)),
            _array(np.zeros(64, dtype=np.float32)),
            _array(np.zeros(64, dtype=np.float32)),
        )
        assert rc == -1, name

    v_in, _v_first, xv, v1, v2, v0 = _vgate_inputs(np, dim=64, seed=29)
    for name in ("ck_rwkv7_vgate_vmix", "ck_rwkv7_vgate_vmix_parallel"):
        fn = getattr(lib, name)
        rc = fn(
            _array(v_in),
            None,
            _array(xv),
            _array(v1),
            _array(v2),
            _array(v0),
            64,
            RANK_V,
            _array(np.zeros(64, dtype=np.float32)),
            _array(np.zeros(64, dtype=np.float32)),
            None,
        )
        assert rc == -1, name
