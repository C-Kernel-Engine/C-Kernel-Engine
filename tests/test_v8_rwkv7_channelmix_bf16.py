"""RWKV-7 channelmix: BF16-stored weights must be bitwise identical to FP32.

The BF16 provider widens every stored weight with ``bf16_to_float`` -- an exact
BF16 -> FP32 upcast -- and then runs the *same* multiply and serial reduction
as the FP32 provider. When the FP32 storage is itself an exact BF16 upcast the
two providers must therefore agree bit-for-bit; the test asserts that with no
tolerance. The row-parallel BF16 dispatcher only splits output rows, so it must
agree with the serial BF16 provider exactly too.

The wiring test pins the declarative contract: the model map stores the RWKV-7
FFN weights as BF16, the BF16 kernel map advertises BF16 weight storage, and
the circuit selects it through a uniform-storage selector while keeping the
FP32 provider available.
"""

from __future__ import annotations

import ctypes
import json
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
U16 = ctypes.c_uint16
P = ctypes.POINTER(F32)
PU = ctypes.POINTER(U16)

BF16_ARGS = [
    P, P, P, PU, PU, P, P,
    ctypes.c_int, ctypes.c_int, P, ctypes.c_size_t,
]
FP32_ARGS = [
    P, P, P, P, P, P, P,
    ctypes.c_int, ctypes.c_int, P, ctypes.c_size_t,
]

DIM = 2048
HIDDEN = 8192
THREADS = 4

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
        "-std=c11", "-O3", "-march=native", "-fPIC",
        "-I", str(ROOT / "include"),
        "-I", str(ROOT / "version" / "v8" / "src"),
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
        "/* Never called: this test only exercises the channelmix provider. */\n"
        + "".join(f"void {symbol}(void) {{}}\n" for symbol in unused),
        encoding="utf-8",
    )
    stub_obj = tmp_path / "stubs.o"
    _cc(compiler, [*common, "-c", str(stubs), "-o", str(stub_obj)])

    library = tmp_path / "librwkv7_channelmix_bf16.so"
    _cc(
        compiler,
        [
            "-shared", "-o", str(library),
            *[str(obj) for obj in objects], str(stub_obj),
            "-lm", "-lpthread",
        ],
    )
    return library


@pytest.fixture(scope="module")
def lib(tmp_path_factory: pytest.TempPathFactory):
    os.environ["CK_NUM_THREADS"] = str(THREADS)
    path = _build(tmp_path_factory.mktemp("channelmix_bf16"))
    module = ctypes.CDLL(str(path))
    for name in (
        "ck_rwkv7_channelmix_decode",
        "ck_rwkv7_channelmix_decode_parallel",
        "ck_rwkv7_channelmix_decode_bf16",
        "ck_rwkv7_channelmix_decode_bf16_parallel",
    ):
        fn = getattr(module, name)
        fn.argtypes = BF16_ARGS if "bf16" in name else FP32_ARGS
        fn.restype = ctypes.c_int
    ok32 = module.ck_rwkv7_channelmix_parallel_binding_ok
    ok32.argtypes = [P] * 8 + [ctypes.c_int, ctypes.c_int]
    ok32.restype = ctypes.c_int
    ok16 = module.ck_rwkv7_channelmix_bf16_parallel_binding_ok
    ok16.argtypes = [P] * 3 + [PU, PU, P, P, P, ctypes.c_int, ctypes.c_int]
    ok16.restype = ctypes.c_int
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


def _f32(values) -> ctypes.Array:
    return values.ctypes.data_as(P)


def _u16(values) -> ctypes.Array:
    return values.ctypes.data_as(PU)


def _bits(array):
    return array.view("uint32")


def _bf16_bits(values, np):
    """Round an FP32 array to BF16 with round-to-nearest-even and return bits."""
    u32 = values.view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def _upcast(bits, shape, np):
    return (bits.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def _inputs(np, *, dim: int, hidden: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(dim, dtype=np.float32)
    shift = rng.standard_normal(dim, dtype=np.float32)
    mu = rng.random(dim, dtype=np.float32)
    wk_f = rng.standard_normal((hidden, dim), dtype=np.float32) * 0.2
    wv_f = rng.standard_normal((dim, hidden), dtype=np.float32) * 0.05
    wk_b = _bf16_bits(wk_f.ravel(), np).reshape(hidden, dim)
    wv_b = _bf16_bits(wv_f.ravel(), np).reshape(dim, hidden)
    # Exact BF16 upcast: the FP32 provider sees the same values the BF16
    # provider reads, so their arithmetic must agree bit-for-bit.
    wk_exact = _upcast(wk_b, (hidden, dim), np)
    wv_exact = _upcast(wv_b, (dim, hidden), np)
    return x, shift, mu, wk_b, wv_b, wk_exact, wv_exact


def _run_fp32(np, fn, x, shift, mu, wk, wv, *, shift_out=None, out=None):
    dim = x.shape[0]
    hidden = wk.shape[0]
    shift_out = np.zeros(dim, np.float32) if shift_out is None else shift_out
    out = np.zeros(dim, np.float32) if out is None else out
    scratch = np.zeros(dim + hidden + 8, dtype=np.float32)
    rc = fn(
        _f32(x), _f32(shift), _f32(mu), _f32(wk), _f32(wv),
        _f32(shift_out), _f32(out),
        dim, hidden, _f32(scratch), scratch.size,
    )
    assert rc == 0
    return shift_out, out


def _run_bf16(np, fn, x, shift, mu, wk_b, wv_b, *, shift_out=None, out=None):
    dim = x.shape[0]
    hidden = wk_b.shape[0]
    shift_out = np.zeros(dim, np.float32) if shift_out is None else shift_out
    out = np.zeros(dim, np.float32) if out is None else out
    scratch = np.zeros(dim + hidden + 8, dtype=np.float32)
    rc = fn(
        _f32(x), _f32(shift), _f32(mu), _u16(wk_b), _u16(wv_b),
        _f32(shift_out), _f32(out),
        dim, hidden, _f32(scratch), scratch.size,
    )
    assert rc == 0
    return shift_out, out


@pytest.mark.parametrize("dim,hidden", [(8, 32), (64, 128), (DIM, HIDDEN)])
def test_bf16_serial_matches_fp32_on_exact_upcast(lib, dim, hidden) -> None:
    np = pytest.importorskip("numpy")
    x, shift, mu, wk_b, wv_b, wk, wv = _inputs(np, dim=dim, hidden=hidden)

    fp_shift, fp_out = _run_fp32(
        np, lib.ck_rwkv7_channelmix_decode, x, shift, mu, wk, wv
    )
    bf_shift, bf_out = _run_bf16(
        np, lib.ck_rwkv7_channelmix_decode_bf16, x, shift, mu, wk_b, wv_b
    )

    np.testing.assert_array_equal(_bits(bf_shift), _bits(fp_shift))
    np.testing.assert_array_equal(_bits(bf_out), _bits(fp_out))
    assert np.isfinite(bf_out).all()


def test_bf16_parallel_matches_bf16_serial(lib) -> None:
    np = pytest.importorskip("numpy")
    x, shift, mu, wk_b, wv_b, _, _ = _inputs(np, dim=DIM, hidden=HIDDEN)

    serial_shift, serial_out = _run_bf16(
        np, lib.ck_rwkv7_channelmix_decode_bf16, x, shift, mu, wk_b, wv_b
    )
    parallel_shift, parallel_out = _run_bf16(
        np, lib.ck_rwkv7_channelmix_decode_bf16_parallel, x, shift, mu, wk_b, wv_b
    )

    np.testing.assert_array_equal(_bits(parallel_shift), _bits(serial_shift))
    np.testing.assert_array_equal(_bits(parallel_out), _bits(serial_out))
    assert np.isfinite(parallel_out).all()


def test_bf16_parallel_preserves_in_place_carry(lib) -> None:
    np = pytest.importorskip("numpy")
    x, shift, mu, wk_b, wv_b, _, _ = _inputs(np, dim=DIM, hidden=HIDDEN, seed=11)

    serial_shift, serial_out = _run_bf16(
        np, lib.ck_rwkv7_channelmix_decode_bf16, x, shift, mu, wk_b, wv_b
    )
    inplace = shift.copy()
    parallel_shift, parallel_out = _run_bf16(
        np, lib.ck_rwkv7_channelmix_decode_bf16_parallel,
        x, inplace, mu, wk_b, wv_b, shift_out=inplace,
    )
    np.testing.assert_array_equal(_bits(parallel_shift), _bits(serial_shift))
    np.testing.assert_array_equal(_bits(parallel_out), _bits(serial_out))


def test_bf16_rejects_bad_scratch_like_serial(lib) -> None:
    np = pytest.importorskip("numpy")
    x, shift, mu, wk_b, wv_b, _, _ = _inputs(np, dim=64, hidden=128)
    scratch = np.zeros(8, dtype=np.float32)
    for name in (
        "ck_rwkv7_channelmix_decode_bf16",
        "ck_rwkv7_channelmix_decode_bf16_parallel",
    ):
        fn = getattr(lib, name)
        rc = fn(
            _f32(x), _f32(shift), _f32(mu), _u16(wk_b), _u16(wv_b),
            _f32(x.copy()), _f32(np.zeros(64, np.float32)),
            64, 128, _f32(scratch), scratch.size,
        )
        assert rc == -1, name


def _preprocess(tmp_path: Path, *, parallel_define: bool) -> str:
    compiler = _compiler()
    source = tmp_path / ("call_parallel.c" if parallel_define else "call_plain.c")
    source.write_text(
        ("#define CK_PARALLEL_DECODE 1\n" if parallel_define else "")
        + '#include "ck_parallel_decode_v8.h"\n'
        "int probe(const float *x, const float *s, const float *mu,\n"
        "          const unsigned short *wk, const unsigned short *wv,\n"
        "          float *so, float *o, int dim, int hidden,\n"
        "          float *scratch, unsigned long n) {\n"
        "    return ck_rwkv7_channelmix_decode_bf16(\n"
        "        x, s, mu, wk, wv, so, o, dim, hidden, scratch, n);\n"
        "}\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            compiler, "-E", "-P", "-std=c11",
            "-I", str(ROOT / "include"),
            "-I", str(ROOT / "version" / "v8" / "src"),
            str(source),
        ],
        check=True, capture_output=True, text=True,
    )
    return result.stdout


def test_macro_override_reaches_bf16_parallel_provider(tmp_path: Path) -> None:
    rewritten = _preprocess(tmp_path, parallel_define=True)
    assert "return ck_rwkv7_channelmix_decode_bf16_parallel(" in rewritten
    assert not re.search(r"return ck_rwkv7_channelmix_decode_bf16\(", rewritten)

    plain = _preprocess(tmp_path, parallel_define=False)
    assert "return ck_rwkv7_channelmix_decode_bf16(" in plain


def _load_build_ir():
    import importlib.util
    import sys

    path = ROOT / "version" / "v8" / "scripts" / "build_ir_v8.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("build_ir_v8_cm_bf16", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifest_contract_config_derives_rwkv7_slot_dtypes() -> None:
    build_ir = _load_build_ir()

    def manifest(dtype: str, layers: int = 2) -> dict:
        entries = []
        for layer in range(layers):
            entries.append({"name": f"rwkv7.blocks.{layer}.ffn.key.weight", "dtype": dtype})
            entries.append({"name": f"rwkv7.blocks.{layer}.ffn.value.weight", "dtype": dtype})
        return {"config": {}, "quant_summary": {}, "entries": entries}

    dtypes = build_ir._manifest_contract_config(manifest("bf16"))["layer_weight_dtypes"]
    assert dtypes["ffn_Wk"] == "bf16"
    assert dtypes["ffn_Wv"] == "bf16"
    config = {"layer_weight_dtypes": dtypes}
    op = "decoder.rwkv7_channelmix"
    assert not build_ir._contract_selector_matches(
        {"config_not_equals": {"layer_weight_dtypes.ffn_Wk": "bf16"}}, config, op
    )
    assert build_ir._contract_selector_matches(
        {"config_equals": {
            "layer_weight_dtypes.ffn_Wk": "bf16",
            "layer_weight_dtypes.ffn_Wv": "bf16",
        }}, config, op
    )

    fp32 = build_ir._manifest_contract_config(manifest("fp32"))["layer_weight_dtypes"]
    assert fp32["ffn_Wk"] == "fp32"
    fp32_config = {"layer_weight_dtypes": fp32}
    assert build_ir._contract_selector_matches(
        {"config_not_equals": {"layer_weight_dtypes.ffn_Wk": "bf16"}}, fp32_config, op
    )
    assert not build_ir._contract_selector_matches(
        {"config_equals": {
            "layer_weight_dtypes.ffn_Wk": "bf16",
            "layer_weight_dtypes.ffn_Wv": "bf16",
        }}, fp32_config, op
    )

    # Mixed storage cannot select either global provider; the key is withheld
    # so selection fails closed instead of silently mixing providers.
    mixed = manifest("bf16")
    mixed["entries"][0]["dtype"] = "fp32"
    mixed_dtypes = build_ir._manifest_contract_config(mixed)["layer_weight_dtypes"]
    assert "ffn_Wk" not in mixed_dtypes


def test_bf16_provider_wiring_is_explicit_and_keeps_fp32() -> None:
    model_map = json.loads(
        (ROOT / "version" / "v8" / "model_maps" / "safetensors_ck_map.json").read_text()
    )
    refs = {
        ref["target"]: ref
        for ref in model_map["architectures"]["rwkv7"]["tensor_refs"]
    }
    assert refs["rwkv7.blocks.{L}.ffn.key.weight"]["dtype"] == "bf16"
    assert refs["rwkv7.blocks.{L}.ffn.value.weight"]["dtype"] == "bf16"

    bf16_map = json.loads(
        (ROOT / "version" / "v8" / "kernel_maps"
         / "rwkv7_channelmix_decode_bf16.json").read_text()
    )
    assert bf16_map["op"] == "rwkv7_channelmix_decode"
    assert bf16_map["quant"]["weight"] == "bf16"
    assert bf16_map["numerical_contract"]["id"] == "rwkv7_channelmix_decode_bf16"
    weights = {weight["name"]: weight["dtype"] for weight in bf16_map["weights"]}
    assert weights["Wk"] == "bf16" and weights["Wv"] == "bf16"
    assert weights["mu"] == "fp32"
    assert bf16_map["numerical_capabilities"][0]["implementation"]["threading"][
        "runtime"
    ] == "serial"

    fp32_map = json.loads(
        (ROOT / "version" / "v8" / "kernel_maps"
         / "rwkv7_channelmix_decode_f32.json").read_text()
    )
    assert fp32_map["quant"]["weight"] == "fp32"
    assert fp32_map["operation_interface"] != bf16_map["operation_interface"]

    circuit = json.loads(
        (ROOT / "version" / "v8" / "circuits" / "rwkv7.json").read_text()
    )
    entries = circuit["required_numerical_contracts"]
    fp32_entry = entries["decoder.rwkv7_channelmix"]
    bf16_entry = entries["decoder.rwkv7_channelmix_bf16"]
    assert fp32_entry["selector"]["config_not_equals"][
        "layer_weight_dtypes.ffn_Wk"
    ] == "bf16"
    assert bf16_entry["selector"]["config_equals"] == {
        "layer_weight_dtypes.ffn_Wk": "bf16",
        "layer_weight_dtypes.ffn_Wv": "bf16",
    }
    assert bf16_entry["phases"]["decode"]["contract_id"] == (
        "rwkv7_channelmix_decode_bf16"
    )
    # The circuit still certifies the FP32 provider as an accepted alternative.
    accepted = circuit["contract"]["provider_numerical_requirements"][
        "rwkv7_channelmix_decode"
    ]
    assert "rwkv7_channelmix_decode_fp32" in accepted
    assert "rwkv7_channelmix_decode_bf16" in accepted
