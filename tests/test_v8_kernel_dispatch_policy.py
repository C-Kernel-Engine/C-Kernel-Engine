import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GENERATOR_PATH = ROOT / "version/v8/scripts/generate_kernel_dispatch_policy_v8.py"
OUTPUT_PATH = ROOT / "version/v8/src/ck_kernel_dispatch_policy_v8.inc"
Q4_MAP = ROOT / "version/v8/kernel_maps/gemm_nt_q4_k_q8_k.json"
Q6_MAP = ROOT / "version/v8/kernel_maps/gemm_nt_q6_k_q8_k.json"
PREFILL_SOURCE = ROOT / "version/v8/src/ck_parallel_prefill_v8.c"


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_kernel_dispatch_policy_v8", GENERATOR_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_dispatch_policy_is_fresh() -> None:
    generator = _load_generator()
    assert OUTPUT_PATH.read_text(encoding="utf-8") == generator.generate()


def test_q4_runtime_policy_owns_x16_shapes_and_tail_schedule() -> None:
    data = json.loads(Q4_MAP.read_text(encoding="utf-8"))
    policies = data["implementation"]["runtime_dispatch"]["policies"]
    prefill = policies["avx512_vnni_x16_prefill"]
    decode = policies["avx512_vnni_x16_decode_prepared"]

    assert prefill["status"] == "candidate"
    assert any(route.get("flags") == ["batched_tail"] for route in prefill["routes"])
    assert any(route.get("max_threads") == 20 for route in prefill["routes"])
    assert all(route.get("m") == 1 for route in decode["routes"])


def test_q6_runtime_policy_owns_shape_scheduling() -> None:
    data = json.loads(Q6_MAP.read_text(encoding="utf-8"))
    routes = data["implementation"]["runtime_dispatch"]["policies"]["prefill_schedule"]["routes"]

    assert routes[0] == {
        "min_m": 4,
        "max_m": 63,
        "n": 10240,
        "k": 5120,
        "tile_m": 16,
        "tile_n": 64,
        "flags": ["output_tiles", "compact_m4"],
    }
    assert routes[-1] == {"min_m": 1, "tile_m": 16, "tile_n": 256}


def test_q6_slab_interleave_matches_single_columns(tmp_path):
    """Use one-column tiles as the original reduction, including output guards."""
    import subprocess

    src = tmp_path / "slab.c"
    src.write_text(r'''
#include <assert.h>
#include <string.h>
#include "ckernel_engine.h"
#include "ckernel_quant.h"
void gemm_nt_q6_k_q8_k_tiled_parity_tile(const void *, const void *, const float *,
                                         float *, int, int, int, int, int, int, int);
static unsigned seed = 73;
static unsigned byte(void) {
    seed = 1664525u * seed + 1013904223u;
    return seed >> 24;
}
int main(void) {
    enum { M=21, N=24, B=5 };
    block_q6_K w[N*B];
    block_q8_K a[M*B];
    float bias[N], result[M*N], ref[M*N];
    for (int i=0; i<N; ++i) bias[i] = (int)byte() - 123.125f;
    for (int i=0; i<N*B; ++i) {
        for (int j=0; j<sizeof(w[i]); ++j) ((unsigned char *)&w[i])[j] = byte();
        w[i].d = 0x2400 + byte();
    }
    for (int i=0; i<M*B; ++i) {
        a[i].d = (byte()+1) * 0.00031f;
        for (int g=0; g<16; ++g) {
            a[i].bsums[g] = 0;
            for (int j=0; j<16; ++j) {
                a[i].qs[16*g+j] = (int)byte()-128;
                a[i].bsums[g] += a[i].qs[16*g+j];
            }
        }
    }
    for (int rows=7; rows<=18; ++rows)
    for (int cols=7; cols<=21; ++cols)
    for (int blocks=1; blocks<=B; blocks+=2) {
        const float *b = (rows+cols)%2 ? bias : NULL;
        memset(result, 0xa5, sizeof(result));
        memcpy(ref, result, sizeof(ref));
        for (int n=2; n<2+cols; ++n)
            gemm_nt_q6_k_q8_k_tiled_parity_tile(a,w,b,ref,M,N,blocks*256,1,1+rows,n,n+1);
        gemm_nt_q6_k_q8_k_tiled_parity_tile(a,w,b,result,M,N,blocks*256,1,1+rows,2,2+cols);
        assert(!memcmp(result,ref,sizeof(result)));
    }
}
''')
    exe = tmp_path / "slab"
    subprocess.run(["cc", "-O3", "-march=native", "-ffunction-sections", "-fdata-sections",
                    "-Iinclude", str(src), "src/kernels/gemm_kernels_q6k_q8k.c",
                    "-Wl,--gc-sections", "-lm", "-o", str(exe)], cwd=ROOT, check=True)
    subprocess.run([str(exe)], check=True, timeout=30)


def test_shared_prefill_runtime_has_no_qwen36_shape_dispatch() -> None:
    source = PREFILL_SOURCE.read_text(encoding="utf-8").lower()
    assert "qwen36_recurrent_qkv" not in source
    assert "ck_should_use_qwen36" not in source
    assert "qwen36_decode_shape" not in source


def test_parallel_x8_pack_is_byte_exact_and_cached(tmp_path):
    """Exercise the real packer and pool without downloading model weights."""
    import platform
    import subprocess

    src = tmp_path / "packing.c"
    src.write_text(r'''
#include "ck_parallel_prefill_v8.c"
#include <assert.h>

static void check(ck_threadpool_t *pool, int n, int k, int active, int parallel) {
    size_t input_bytes = (size_t)n * (k / QK_K) * sizeof(block_q4_K);
    size_t bytes = (size_t)((n + 7) / 8) * (k / QK_K) * q4_k_packed_vnni_x8_block_size();
    unsigned char *input = malloc(input_bytes);
    void *reference = malloc(bytes);
    assert(input && reference);
    for (size_t i=0; i<input_bytes; ++i) input[i] = (unsigned char)(i * 17u + i / 257u);
    pack_q4_k_to_packed_vnni_x8(input, reference, n, k);
    for (int repeat = 0; repeat < 2; ++repeat) {
        void *owned = NULL;
        void *tmp = ck_get_q4k_packed_vnni_x8_cached(input, n, k, pool, active, &owned);
        assert(tmp && tmp == owned && !memcmp(tmp, reference, bytes));
        free(owned);
    }
    ck_threadpool_profile_reset(pool);
    if (active == 0) {
        assert(ck_q4k_prepare_vnni_x8_weight(input, n, k));
        assert(ck_q4k_prepare_vnni_x8_weight(input, n, k));
    }
    void *out = ck_get_q4k_packed_vnni_x8_cached(input, n, k, pool, active, NULL);
    assert(out && !memcmp(out, reference, bytes));
    assert(ck_get_q4k_packed_vnni_x8_cached(input, n, k, pool, active, NULL) == out);
    void *owned = NULL;
    assert(ck_get_q4k_packed_vnni_x8_cached(input, n, k, pool, active, &owned) == out);
    assert(!owned);
    ck_threadpool_profile_t stats;
    ck_threadpool_profile_snapshot(pool, &stats);
    assert(stats.dispatch_count == (uint64_t)parallel);
    ck_parallel_prefill_release_transient_caches();
    free(input);
    free(reference);
}
static void lifetime(void) {
    block_q4_K weights[8] = {0}, lazy[8] = {0};
    assert(setenv("CK_PREFILL_RETAIN_Q4_X8", "0", 1) == 0);
    assert(ck_q4k_prepare_vnni_x8_weight(weights, 8, 256));
    ck_parallel_prefill_release_transient_caches();
    assert(!ck_find_prepared_q4k_packed_vnni_x8(weights, 8, 256));
    assert(setenv("CK_PREFILL_RETAIN_Q4_X8", "1", 1) == 0);
    assert(ck_q4k_prepare_vnni_x8_weight(weights, 8, 256));
    const void *pack = ck_find_prepared_q4k_packed_vnni_x8(weights, 8, 256);
    assert(pack);
    assert(ck_prepare_x8_entry(lazy, 8, 256, 0));
    for (int i=0; i<3; ++i) {
        ck_parallel_prefill_release_transient_caches();
        assert(ck_find_prepared_q4k_packed_vnni_x8(weights, 8, 256) == pack);
        assert(!ck_find_prepared_q4k_packed_vnni_x8(lazy, 8, 256));
    }
    ck_q4k_packed_weight_cache_clear();
    assert(!ck_find_prepared_q4k_packed_vnni_x8(weights, 8, 256));
}
static void nested(int ith, int nth, void *arg) {
    (void)nth;
    if (ith == 0) check(arg, 1024, 5120, 4, 0);
}
int main(void) {
    ck_threadpool_t *pool = ck_threadpool_create(4);
    assert(pool);
    if (ck_q4k_packed_vnni_x8_available()) lifetime();
    check(pool, 9, 256, 4, 0);
    check(pool, 1024, 5120, 1, 0);
    check(pool, 1024, 5120, 4, 1);
    check(pool, 1031, 5120, 3, 1);
    ck_threadpool_dispatch_n(pool, 4, nested, pool);
    ck_threadpool_destroy(pool);
    if (ck_q4k_packed_vnni_x8_available()) {
        pool = ck_threadpool_global();
        check(pool, 1031, 5120, 0, ck_threadpool_n_threads(pool) > 1);
        ck_threadpool_global_destroy();
    }
    return 0;
}
''')
    binary = tmp_path / "packing"
    native = ["-march=native"] if platform.machine() in ("x86_64", "AMD64") else []
    subprocess.run(["cc", "-O2", "-std=gnu11", *native, "-ffunction-sections", "-fdata-sections",
                    "-Iinclude", "-Iversion/v8/src", str(src), "src/ck_threadpool.c", "src/ckernel_strict.c",
                    "src/kernels/gemm_kernels_q4k_q8k_vnni.c", "-Wl,--gc-sections",
                    "-lm", "-pthread", "-o", str(binary)], cwd=ROOT, check=True)
    subprocess.run([str(binary)], check=True, timeout=30)


def test_q80_parallel_pairs_preserve_single_row_results():
    """Exercise paired tiles, odd worker ranges, bias, and the wide-row fallback."""
    import ctypes as ct
    import numpy as np
    import pytest

    path = ROOT / "build/libckernel_engine.so"
    if not path.exists():
        pytest.skip("build the native engine for Q8_0 parity")
    lib = ct.CDLL(str(path))
    ptr, dim = ct.c_void_p, ct.c_int
    mm = lib.gemm_nt_q8_0_q8_0_contract_parallel_dispatch
    mv = lib.gemv_q8_0_q8_0_contract
    mv.argtypes, mv.restype = [ptr, ptr, ptr, dim, dim], None
    mm.argtypes, mm.restype = [ptr] * 4 + [dim] * 3, None
    rng = np.random.default_rng(138)
    for m, n, k in ((67, 517, 5120), (35, 513, 1024), (11, 129, 8192), (11, 129, 8224)):
        a = rng.standard_normal((m, k), dtype=np.float32)
        w = rng.integers(0, 256, (n, k // 32, 34), dtype=np.uint8)
        w[:, :, :2] = rng.uniform(.001, .03, (n, k // 32, 1)).astype("<f2").view(np.uint8)
        ref = np.empty((m, n), np.float32)
        for row in range(m):
            mv(ref[row].ctypes.data, w.ctypes.data, a[row].ctypes.data, n, k)
        for bias in (None, rng.standard_normal(n, dtype=np.float32)):
            y = np.full_like(ref, np.nan)
            mm(a.ctypes.data, w.ctypes.data, None if bias is None else bias.ctypes.data,
               y.ctypes.data, m, n, k)
            expected = ref if bias is None else ref + bias
            assert np.isfinite(y).all()
            assert y.tobytes() == expected.tobytes()


def test_direct_q4_is_opt_in_and_follows_prepared_weights():
    policies = json.loads(Q4_MAP.read_text())['implementation']['runtime_dispatch']['policies']
    policy = policies['avx512_vnni_direct_decode']
    assert policy['status'] == 'candidate'
    assert {(r['m'], r['n'], r['k']) for r in policy['routes']} == {
        (1, 17408, 5120), (1, 5120, 17408)}
    source = (ROOT / 'version/v8/src/ck_parallel_prefill_v8.c').read_text()
    body = source.split('void gemv_q4_k_q8_k_repacked_parallel_dispatch(', 1)[1].split('\n}', 1)[0]
    assert body.index('ck_find_prepared_q4k_packed_vnni_x16') < body.index(
        'CK_EXPERIMENTAL_DIRECT_Q4_DECODE') < body.index('ck_get_q4k_packed_meta_x8_cached')
    assert '!ck_strict_parity_enabled()' in body
