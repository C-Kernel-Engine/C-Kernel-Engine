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


def test_shared_prefill_runtime_has_no_qwen36_shape_dispatch() -> None:
    source = PREFILL_SOURCE.read_text(encoding="utf-8").lower()
    assert "qwen36_recurrent_qkv" not in source
    assert "ck_should_use_qwen36" not in source
    assert "qwen36_decode_shape" not in source


def test_parallel_x8_pack_is_byte_exact_and_cached(tmp_path):
    """Exercise the real packer and pool without downloading model weights."""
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
    ck_threadpool_profile_reset(pool);
    void *out = ck_get_q4k_packed_vnni_x8_cached(input, n, k, pool, active);
    assert(out && !memcmp(out, reference, bytes));
    assert(ck_get_q4k_packed_vnni_x8_cached(input, n, k, pool, active) == out);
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
    return 0;
}
''')
    binary = tmp_path / "packing"
    subprocess.run(["cc", "-O2", "-march=native", "-std=gnu11", "-ffunction-sections", "-fdata-sections",
                    "-Iinclude", "-Iversion/v8/src", str(src), "src/ck_threadpool.c", "src/ckernel_strict.c",
                    "src/kernels/gemm_kernels_q4k_q8k_vnni.c", "-Wl,--gc-sections",
                    "-lm", "-pthread", "-o", str(binary)], cwd=ROOT, check=True)
    subprocess.run([str(binary)], check=True, timeout=30)
