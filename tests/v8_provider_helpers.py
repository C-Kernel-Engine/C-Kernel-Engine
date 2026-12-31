"""Contiguous native buffers for numerical provider comparisons."""

import ctypes as ct
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def engine():
    torch_cpu = Path(torch.__file__).parent / "lib/libtorch_cpu.so"
    with pytest.MonkeyPatch.context() as patch:
        # AVX-512 GQA math resolves both Sleef_expf16_u10 and
        # cblas_sgemm_batch. PyTorch loads these with local visibility.
        if torch_cpu.is_file():
            for key in ("CK_SLEEF_LIBRARY", "CK_MKL_LIBRARY"):
                if key not in os.environ:
                    patch.setenv(key, str(torch_cpu))
        yield ct.CDLL(str(Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"))


@pytest.fixture(scope="module")
def pointwise_runtime(engine, tmp_path_factory):
    """Build the BF16 test providers against the loaded CKE engine once per module."""

    tmp_path = tmp_path_factory.mktemp("bf16-pointwise")
    root = Path(__file__).resolve().parents[1]
    lib = tmp_path / "pointwise.so"
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-I" + str(root / "include"),
                    str(root / "src/kernels/bf16_pointwise_train.c"),
                    str(root / "src/kernels/bf16_checked_tensor_ops.c"),
                    str(root / "build/libckernel_engine.so"), "-lm", "-o", str(lib)], check=True)
    return ct.CDLL(str(lib))


def invoke(engine, name, *args, status=False):
    fn = getattr(engine, name)
    params = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            assert arg.is_contiguous() and arg.dtype == torch.float32
            params.append(ct.c_void_p(arg.data_ptr()))
        elif isinstance(arg, np.ndarray):
            assert arg.flags.c_contiguous
            params.append(ct.c_void_p(arg.ctypes.data))
        elif arg is None:
            params.append(ct.c_void_p())
        elif isinstance(arg, float):
            params.append(ct.c_float(arg))
        elif isinstance(arg, int):
            params.append(ct.c_int(arg))
        else:
            assert isinstance(arg, ct.c_size_t)
            params.append(arg)
    fn.argtypes = list(map(type, params))
    fn.restype = ct.c_int if status else None
    return fn(*params)


def values(*shape, seed=1):
    rng = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=rng).bfloat16().float()


def bf16_bits(tensor):
    return tensor.bfloat16().view(torch.int16).numpy()


def require_mkl_symbols(monkeypatch, *symbols):
    """Preflight runtime primitives before entering a fail-fast generated provider."""
    default = Path(torch.__file__).parent / "lib/libtorch_cpu.so"
    path = os.environ.get("CK_MKL_LIBRARY", str(default))
    library = ct.CDLL(path)
    for symbol in symbols:
        if not hasattr(library, symbol):
            pytest.fail(f"{path} does not export required MKL primitive {symbol}")
    monkeypatch.setenv("CK_MKL_LIBRARY", path)


@pytest.fixture
def last_logits_runtime(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "version/v8/scripts"))
    from codegen_prefill_v8 import emit_prefill_op

    code = emit_prefill_op({"op": "copy_last_logits", "function": "memmove"},
                           0, {"vocab_size": 37})
    src = tmp_path / "copy.c"
    src.write_text("""
#include <string.h>
#define A_LOGITS 16
void run(unsigned char *base, int num_tokens) {
    struct Model { unsigned char *bump; } m = {base}, *model = &m;
""" + code + "\n}\n")
    lib = tmp_path / "copy.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-O2", str(src), "-o", str(lib)], check=True)
    return ct.CDLL(str(lib))


@pytest.fixture
def tokenizer_runtime():
    root = Path(__file__).resolve().parents[1]
    lib = ct.CDLL(str(root / "build/libckernel_tokenizer.so"))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.ck_tokenizer_create.argtypes = [integer]
    lib.ck_tokenizer_create.restype = ptr
    lib.ck_tokenizer_free.argtypes = [ptr]
    lib.ck_tokenizer_free.restype = None
    lib.ck_tokenizer_load_binary.argtypes = [ptr, integer, ptr, ct.c_char_p, integer, ptr]
    lib.ck_tokenizer_encode.argtypes = [ptr, ct.c_char_p, integer, ptr, integer]
    return lib
