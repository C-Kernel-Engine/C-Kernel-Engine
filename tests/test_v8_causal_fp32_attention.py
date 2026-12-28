"""Test both registered causal FP32-query entries against independent tensor math."""
import ctypes as C
from pathlib import Path
import subprocess

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_avx512_staging_against_strided_control(tmp_path):
    """Compare the same keys with and without padding across 32-key tile edges."""
    import shutil
    if not shutil.which("gcc") or not Path("/proc/cpuinfo").exists() or (
            "avx512f" not in Path("/proc/cpuinfo").read_text()):
        pytest.skip("requires native GCC AVX512F")
    source = tmp_path / "staging.c"
    source.write_text(r"""#include "src/kernels/attention_kernels.c"
#include <string.h>
int main(void) {
    static float q[64], k[257*64], v[257*64], kp[257*80], vp[257*80], a[64], b[80];
    void (*volatile query)(const float *,const float *,const float *,int,int,int,float,float *) =
        attention_flash_query_causal_avx512;
    for (int i = 0; i < 64; ++i) q[i] = sinf(i+1);
    for (int i = 0; i < 257*64; ++i) {
        int offset = i/64*80 + i%64;
        kp[offset] = k[i] = cosf(i*0.007f);
        vp[offset] = v[i] = sinf(i*0.017f);
    }
    for (int trial = 0; trial < 3; ++trial) {
        if (trial) for (int i = 0; i < 257; ++i) {
            memset(k+i*64, 0, 64*sizeof(float));
            k[i*64] = trial == 1 ? i*0.08f : 0;
            memcpy(kp+i*80, k+i*64, 64*sizeof(float));
        }
        for (int n = 31; n <= 257; ++n) {
            query(q,k,v,n,64,64,0.125f,a);
            query(q,kp,vp,n,64,80,0.125f,b);
            if (memcmp(a,b,sizeof a)) {
                fprintf(stderr,"trial=%d count=%d\n",trial,n);
                return 1;
            }
        }
    }
    return 0;
}
""")
    binary = tmp_path / "staging"
    subprocess.run(["gcc", "-I.", "-Iinclude", "-O3", "-march=native", "-fno-math-errno",
                    "-ffunction-sections", "-fdata-sections", str(source), "-Wl,--gc-sections",
                    "-lm", "-o", str(binary)], cwd=ROOT, check=True)
    subprocess.run([str(binary)], check=True)


@pytest.fixture(scope="module")
def engine():
    subprocess.run(["make", "-s", "build/libckernel_engine.so"], cwd=ROOT, check=True)
    return C.CDLL(str(ROOT / "build/libckernel_engine.so"))


@pytest.mark.parametrize("dim", [7, 64, 96, 128])
@pytest.mark.parametrize("prescale", [False, True])
def test_causal_fp32_query_strided(engine, dim, prescale):
    import torch

    h, g, t, capacity, width = 4, 2, 17, 23, dim + 3
    rng = np.random.default_rng(6119)
    q = rng.standard_normal((h, t, width), dtype=np.float32)
    k, v = rng.standard_normal((2, g, capacity, width), dtype=np.float32)
    k[:, t:] = np.nan
    v[:, t:] = np.nan
    query = torch.from_numpy(q[:, :, :dim])
    keys, values = [torch.from_numpy(x[:, :t, :dim]).half().float().repeat_interleave(h // g, 0)
                    for x in (k, v)]
    mask = torch.ones(t, t, dtype=torch.bool).triu(1)
    scale = np.float32(1) / np.sqrt(np.float32(dim))
    scores = (query * scale) @ keys.transpose(1, 2) if prescale else (query @ keys.transpose(1, 2)) * scale
    expected = (scores.masked_fill(mask, -torch.inf).softmax(-1) @ values).numpy()
    scratch = np.empty((2, *k.shape), dtype=np.float32)
    result = np.full_like(q, np.nan)
    prefill = engine.attention_forward_causal_head_major_gqa_flash_strided_f16kv_fp32_workspace
    decode = engine.attention_forward_decode_head_major_gqa_flash_f16kv_fp32
    if prescale:
        prefill = engine.attention_forward_causal_head_major_gqa_flash_strided_f16kv_fp32_prescale_workspace
        decode = engine.attention_forward_decode_head_major_gqa_flash_f16kv_fp32_prescale
    decode.argtypes = [C.c_void_p] * 4 + [C.c_int] * 6
    prefill.argtypes = decode.argtypes + [C.c_void_p, C.c_size_t]
    prefill.restype = decode.restype = None
    prefill(q.ctypes.data, k.ctypes.data, v.ctypes.data, result.ctypes.data,
            h, g, t, dim, width, capacity, scratch.ctypes.data, scratch.nbytes)
    np.testing.assert_allclose(result[:, :, :dim], expected, atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(result[:, :, dim:], 0)
    for i in range(t):
        row = np.ascontiguousarray(q[:, i])
        actual = np.full_like(row, np.nan)
        decode(row.ctypes.data, k.ctypes.data, v.ctypes.data, actual.ctypes.data,
               h, g, i + 1, capacity, dim, width)
        np.testing.assert_allclose(actual[:, :dim], expected[:, i], atol=2e-6, rtol=2e-6)
        if dim == 128:
            # Compare the staged prefill with the one-query decode path at every prefix.
            np.testing.assert_array_equal(actual.view(np.uint32), result[:, i].view(np.uint32))
        np.testing.assert_array_equal(actual[:, dim:], 0)


def test_factored_recursive_theta(engine):
    n, width = 51, 64
    factors = np.linspace(1, 8, width // 2, dtype=np.float32)
    c, s = np.zeros((2, n, width // 2), dtype=np.float32)
    fn = engine.rope_precompute_cache_factored_llama_cpu
    fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_float, C.c_int, C.c_char_p, C.c_float, C.c_void_p]
    fn.restype = None
    fn(c.ctypes.data, s.ctypes.data, n, width, 500000, width, b"none", 1, factors.ctypes.data)
    step = np.float32(500000 ** (-2 / width))
    theta = np.arange(n, dtype=np.float32)
    for i, factor in enumerate(factors):
        np.testing.assert_allclose(c[:, i], np.cos(theta / factor), atol=1e-7, rtol=0)
        np.testing.assert_allclose(s[:, i], np.sin(theta / factor), atol=1e-7, rtol=0)
        theta *= step


@pytest.mark.parametrize("family", ["llama", "phi3"])
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_lowered_causal_attention(engine, tmp_path, family, phase):
    """Compile the resolved call with packed KV and compare with independent causal GQA."""
    import hashlib
    import json
    import sys
    import torch
    from version.v8.scripts import resolve_attention_contracts_v8 as resolver
    from version.v8.dsl_compiler.ir_lower_2 import load_kernel_call_abis
    from version.v8.dsl_compiler.ir_lower_3 import generate_ir_lower_3

    v8 = ROOT / "version/v8"
    path = v8 / "circuits" / f"{family}.json"
    doc = json.loads(path.read_text())
    selection = resolver.resolve_contract(
        doc, resolver.load_json(resolver.DEFAULT_CONTRACTS), resolver.load_kernel_capabilities(),
        operation="decoder.attention", phase=phase, mode="bringup", source_circuit_path=path,
    )
    kid = selection["kernel"]["id"]
    assert kid.endswith("_prescale") == (family == "phi3")
    abi = load_kernel_call_abis(legacy_bindings={})[kid]
    provider = json.loads((v8 / "kernel_maps" / abi["source_file"]).read_text())
    h, g, t, d = 4, 2, 7, 96
    dims = dict(num_heads=h, num_kv_heads=g, seq_len=t, head_dim=d, max_seq_len=t)
    # Byte layout is Q, K, V, rounded KV workspace, output.
    bank = g * t * d
    scratch = [
        dict(name=name, scratch_offset=offset * bank * 4, size=count * bank * 4)
        for name, offset, count in (("q_scratch", 0, 2), ("k_scratch", 2, 1),
                                    ("v_scratch", 3, 1), ("rounded_kv", 4, 2))
    ]
    op = dict(kernel=kid, op="attention", function=provider["impl"]["function"],
              idx=0, layer=0, section="body", params=dims, scratch=scratch,
              activations={"q": dict(activation_offset=0)},
              outputs={"out": dict(activation_offset=6 * bank * 4)})
    plan = generate_ir_lower_3(dict(config=dims, operations=[op]), phase)
    call, = plan["operations"]
    assert call["call_abi"]["source_file"] == abi["source_file"]
    assert call["function"] == provider["impl"]["function"]
    args = ", ".join(a["expr"] for a in call["args"])
    src = tmp_path / "attention.c"
    src.write_text(f"""
#include "ckernel_engine.h"
void replay(unsigned char *ACT) {{
    enum {{ NUM_KV_HEADS={g}, MAX_SEQ_LEN={t} }};
    struct session {{ float *kv_cache; int pos; }} local = {{(float *)ACT + {2*bank}, {t-1}}};
    struct session *model = &local;
    {call['function']}({args});
}}
""")
    so = tmp_path / "attention.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-Werror=implicit-function-declaration",
                    "-Iinclude", str(src), engine._name, "-o", str(so)], cwd=ROOT, check=True)
    fn = C.CDLL(str(so)).replay
    fn.argtypes, fn.restype = [C.c_void_p], None
    rng = np.random.default_rng(6119)
    q = rng.standard_normal((h, t, d), dtype=np.float32)
    kv = rng.standard_normal((2, g, t, d), dtype=np.float32)
    arena = np.full(8 * bank, np.nan, dtype=np.float32)
    rows = q if phase == "prefill" else q[:, -1:]
    arena[:rows.size] = rows.ravel()
    arena[2*bank:4*bank] = kv.ravel()
    fn(arena.ctypes.data)
    k, v = torch.from_numpy(kv).half().float().repeat_interleave(h // g, 1)
    scores = (torch.from_numpy(q) @ k.transpose(1, 2)) / d**0.5
    expected = scores.masked_fill(torch.ones(t, t).triu(1).bool(), -torch.inf).softmax(-1) @ v
    actual = arena[6*bank:6*bank + rows.size].reshape(rows.shape)
    np.testing.assert_allclose(actual, expected[:, -rows.shape[1]:].numpy(), atol=2e-6, rtol=2e-6)
    plan["entry"] = {"function": "replay"}
    sys.audit("cke.attention.replayed", doc, plan, {kid: provider}, hashlib.sha256(so.read_bytes()).hexdigest())
