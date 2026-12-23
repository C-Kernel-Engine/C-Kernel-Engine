"""Named provider comparisons whose certification requires specific CPU libraries."""

import ctypes as ct
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tests.v8_provider_helpers import bf16_bits, engine, invoke, values

ROOT = Path(__file__).resolve().parents[1]


def compare(script, marker, *, library=None):
    env = os.environ.copy()
    if library:
        env["CK_ENGINE_SO"] = str(Path(library).resolve(strict=True))
    result = subprocess.run([sys.executable, str(ROOT / "unittest/bf16" / script)],
                            cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    if "SKIP:" in output:
        pytest.skip(output.strip())
    assert marker in result.stdout, output


def test_vision_mkl(engine):
    library = os.environ.get("CK_COVERAGE_MKL_ENGINE")
    if not library and not hasattr(engine, "mrope_qk_vision_bf16_pytorch_storage"):
        pytest.skip("USE_MKL engine unavailable")
    compare("test_vision_mrope_pytorch_bf16.py", "2/2 exact", library=library)


def test_recurrent_dt():
    compare("test_recurrent_dt_gate_pytorch_fp32.py", "PyTorch recurrent dt gate exact=")


def test_erf_storage():
    if torch.backends.cpu.get_cpu_capability() != "AVX512":
        pytest.skip("AVX-512 unavailable")
    compare("test_gelu_pytorch_erf_sleef_storage_bf16.py", "2/2 exact")


def test_flash_version_dispatch(engine):
    # Exercise selection even on hosts without AVX-512. Arithmetic is tested separately.
    script = ROOT / "unittest/bf16/test_attention_decode_gqa_pytorch_math_bf16.py"
    with patch.dict(os.environ):
        select = runpy.run_path(str(script))["flash_reduction"]
    assert select("2.8.0+cpu") == 13
    assert select("2.12.1+cpu") == 12
    assert select("2.13.0") == 11
    with pytest.raises(RuntimeError, match="Unverified CPU flash oracle"):
        select("2.99.0+cpu")


def test_prefill_gqa():
    compare("test_attention_decode_gqa_pytorch_math_bf16.py", "native-GQA decode/prefill parity:")


def test_amx_full_attention(engine, tmp_path):
    if not engine.ck_gemm_bf16_amx_available():
        pytest.skip("AMX-BF16 unavailable")
    q, k, v = [values(2, 16, 72, seed=i) for i in (1, 2, 3)]
    out = torch.full_like(q, torch.nan)
    invoke(engine, "attention_forward_full_head_major_gqa_pytorch_cpu_flash_bf16_storage",
           q, k, v, out, 2, 2, 16, 72, 72, 16)
    # The map specifies the 2.8 exp_u20 schedule. Run that oracle even on
    # the newer oneDNN job, on the same CPU and with the same three inputs.
    inputs, result = tmp_path / "qkv.npy", tmp_path / "expected.npy"
    np.save(inputs, torch.stack((q, k, v)).numpy(), allow_pickle=False)
    subprocess.run([
        os.environ.get("CK_TORCH28_PYTHON", sys.executable),
        str(ROOT / "unittest/bf16/pytorch28_flash_reference.py"),
        str(inputs), str(result),
    ], check=True)
    expected = torch.from_numpy(np.load(result, allow_pickle=False))
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def test_amx_gemm(engine):
    if not engine.ck_gemm_bf16_amx_available():
        pytest.skip("AMX-BF16 unavailable")
    compare("test_gemm_storage_contract_bf16.py", "amx_16x32x32 max_diff=0 tol=0 [PASS]")


class DnnlVersion(ct.Structure):
    _fields_ = [("major", ct.c_int), ("minor", ct.c_int), ("patch", ct.c_int),
                ("hash", ct.c_char_p), ("cpu_runtime", ct.c_uint)]


def dnnl_x64_bf16(isa):
    # oneDNN 3.7.1 and 3.12 platform::has_data_type_support(bf16).
    # dnnl_cpu_isa_t encodes capabilities as bit masks, not a ranking.
    avx2_vnni_2, avx512_core = 0x1F, 0x27
    return any(isa & mask == mask for mask in (avx2_vnni_2, avx512_core))


@pytest.mark.parametrize("isa, supported", [
    (0, False), (0x07, False), (0x0F, False), (0x1F, True),
    (0x27, True), (0x67, True), (0xFEF, True), (0x201FF, True),
])
def test_dnnl_bf16_support(isa, supported):
    assert dnnl_x64_bf16(isa) is supported


def unavailable_runtime(version, reason):
    # A missing provisioned library is a setup failure, even on an AVX2 host.
    if os.environ.get("CK_REQUIRED_DNNL_VERSION") == version:
        pytest.fail(reason)
    pytest.skip(reason)


def test_provisioned_runtime_is_required(monkeypatch):
    monkeypatch.setenv("CK_REQUIRED_DNNL_VERSION", "3.12.0")
    with pytest.raises(pytest.fail.Exception):
        require_dnnl(object(), "3.12.0")
    with pytest.raises(pytest.skip.Exception):
        require_dnnl(object(), "3.7.1")


def require_dnnl(engine, version):
    # The native providers abort on any other runtime identity.
    hashes = {"3.7.1": b"8d263e693366ef8db40acc569cc7d8edf644556d",
              "3.12.0": b"80afa71049cd69a3df32adcccb623b12cd7baa22"}
    if not hasattr(engine, "dnnl_version"):
        unavailable_runtime(version, f"requires oneDNN {version}")
    engine.dnnl_version.argtypes = []
    engine.dnnl_version.restype = ct.POINTER(DnnlVersion)
    info = engine.dnnl_version().contents
    actual = f"{info.major}.{info.minor}.{info.patch}"
    if actual != version or info.cpu_runtime != 2 or info.hash != hashes[version]:
        unavailable_runtime(version, f"requires pinned OpenMP oneDNN {version}, found {actual}")
    if platform.machine().lower() in {"x86_64", "amd64"}:
        engine.dnnl_get_effective_cpu_isa.argtypes = []
        engine.dnnl_get_effective_cpu_isa.restype = ct.c_int
        isa = engine.dnnl_get_effective_cpu_isa()
        if not dnnl_x64_bf16(isa):
            pytest.skip(f"oneDNN {version} BF16 needs AVX2 VNNI 2 or AVX-512 Core, got {isa:#x}")


@pytest.mark.parametrize("version", ["3.7.1", "3.12.0"])
def test_onednn_gemm(engine, version):
    require_dnnl(engine, version)
    m, n, k = 8, 64, 32
    x = values(m, k)
    weight = torch.cat((torch.eye(k), -torch.eye(k).roll(1, 0)))
    bias = torch.arange(n).float() / 64
    out = torch.full((m, n), torch.nan)
    args = [x, bf16_bits(weight), bias, out, m, n, k]
    if version == "3.7.1":
        name = "gemm_nt_bf16_pytorch_onednn_brgemm_bf16_storage"
    else:
        name = "gemm_nt_bf16_pytorch_onednn_3_12_brgemm_bf16_storage_workspace"
        for count in (m * k, m * n, n):
            buf = np.empty(count, np.uint16)
            args.extend([buf, ct.c_size_t(buf.nbytes)])
    invoke(engine, name, *args)
    expected = torch.nn.functional.linear(x, weight, bias).bfloat16()
    torch.testing.assert_close(out, expected.float(), atol=0, rtol=0)


def test_onednn_patch(engine):
    require_dnnl(engine, "3.7.1")
    compare("test_patch_projection_pytorch_onednn_bf16.py",
            "Qwen3-VL BF16 patch projection parity: exact", library=engine._name)


FINAL = "audio_encoder_finalize_pytorch_bf16_storage_workspace"
ENC = "audio_fastconformer_block_pytorch_bf16_storage_workspace"
DEC = "audio_transformer_decoder_block_pytorch_bf16_storage_workspace"


def workspace_bytes(engine, name, dims):
    query = getattr(engine, name + "_bytes")
    query.restype = ct.c_size_t
    query.argtypes = [ct.c_int] * len(dims)
    return query(*dims)


def test_audio_workspace_overflow(engine):
    large = 1 << 30
    for dims in [(4, large, 32, 1, large, 3), (4, 32, large, 1, 32, 3),
                 (large, 32, 32, 2, 16, 3)]:
        assert workspace_bytes(engine, ENC, dims) == 0
    for dims in [(2, 4, 32, large, 1, 1, 32), (large, 4, 32, 32, 2, 1, 16),
                 (2, large, 32, 32, 2, 1, 16)]:
        assert workspace_bytes(engine, DEC, dims) == 0


def audio_case(case):
    width = 32
    x = torch.sign(values(4, width)) * 2
    eps = 1e-6
    if case in ("bridge", "logits"):
        n = 32 if case == "bridge" else 64
        proj = torch.eye(width).roll(3, 0).repeat(n // width, 1)
        gamma = torch.linspace(-1, 1, width).bfloat16().float()
        norm = torch.nn.functional.rms_norm(x, (width,), gamma, eps).bfloat16()
        expected = torch.nn.functional.linear(norm.float(), proj)
        return FINAL, [x, bf16_bits(gamma), bf16_bits(proj)], (4, width, n), (eps,), expected
    zero = bf16_bits(torch.zeros(2 * width * width))
    if case == "encoder":
        weights = [zero] * 33
        weights[21] = bf16_bits(torch.ones(width))  # batch norm variance
        expected = x
        # Isolate the two half-step FFNs, attention and convolution residuals.
        for index, bias, scale in [(6, .5, .5), (14, 1., 1.), (25, .125, 1.), (32, -.25, .5)]:
            vec = torch.sign(values(width, seed=index)) * bias
            weights[index] = bf16_bits(vec)
            expected = (expected + scale * vec).bfloat16().float()
        return ENC, [x, *weights], (4, width, width, 1, width, 3), (eps, eps), expected
    weights = [zero] * 18
    weights[10] = weights[13] = bf16_bits(torch.eye(width))
    # Zero Q/K gives uniform cross attention over all encoder frames.
    encoder = torch.sign(values(4, width, seed=7))
    expected = x[:2] + encoder.mean(0)
    return DEC, [x[:2], encoder, *weights], (2, 4, width, width, 1, 1, width), (eps, 10000., 0), expected


@pytest.mark.parametrize("case", ["bridge", "logits", "encoder", "decoder"])
def test_audio_short_workspace(engine, case):
    name, inputs, dims, extra, expected = audio_case(case)
    size = workspace_bytes(engine, name, dims)
    out = torch.full_like(expected, 42.)
    status = invoke(engine, name, *inputs, out, np.empty(max(size, 1), np.uint8),
                    ct.c_size_t(max(0, size - 1)), *dims, *extra, status=True)
    assert status == (-3 if size else -2)
    assert torch.all(out == 42.)


@pytest.mark.parametrize("case", ["bridge", "logits", "encoder", "decoder"])
def test_onednn_audio(engine, case):
    require_dnnl(engine, "3.12.0")
    name, inputs, dims, extra, expected = audio_case(case)
    if name != FINAL and not engine.ck_attention_bf16_pytorch_gqa_available():
        pytest.skip("requires native BF16 attention")
    size = workspace_bytes(engine, name, dims)
    assert size > 0
    out = torch.full_like(expected, torch.nan)
    assert invoke(engine, name, *inputs, out, np.empty(size, np.uint8),
                  ct.c_size_t(size), *dims, *extra, status=True) == 0
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("window", [0, 3])
def test_muse_causal_cache(engine, decode, window):
    require_dnnl(engine, "3.12.0")
    if not engine.ck_muse_attention_compiled():
        pytest.skip("Muse requires an AVX-512 oneDNN build")
    tokens, capacity, dim = 11, 17, 32
    rows = 1 if decode else tokens
    q = values(4, rows, dim)
    k, v = (values(2, capacity, dim, seed=i) for i in (2, 3))
    k[:, tokens:] = v[:, tokens:] = torch.nan
    out = torch.full_like(q, torch.nan)
    mode = "decode" if decode else "causal"
    symbol = f"attention_forward_{mode}_head_major_gqa_muse_eager_bf16_storage"
    dims = [capacity, dim, dim] if decode else [dim, dim, capacity]
    if window:
        symbol += "_sliding"
        dims.append(window)
    scratch = []
    for i, length in enumerate((rows * tokens, tokens * dim, tokens * dim, rows * dim, rows * tokens)):
        buf = np.empty(length, dtype=np.float32 if i == 0 else np.uint16)
        scratch.extend((buf, ct.c_size_t(buf.nbytes)))
    invoke(engine, symbol, q, k, v, out, 4, 2, tokens, *dims, *scratch)
    keys, vals = (t[:, :tokens].bfloat16().repeat_interleave(2, 0) for t in (k, v))
    scores = (q.bfloat16() @ keys.transpose(-1, -2)) * (dim ** -0.5)
    distance = torch.arange(tokens - rows, tokens)[:, None] - torch.arange(tokens)
    allowed = (distance >= 0) & (distance < (window or tokens))
    prob = scores.masked_fill(~allowed, -torch.inf).float().softmax(-1).bfloat16()
    torch.testing.assert_close(out, (prob @ vals).float(), atol=0, rtol=0)
